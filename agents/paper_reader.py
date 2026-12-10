"""
Paper Reader Agent — Queries ArXiv and extracts paper summaries.

Responsibilities:
  • Query ArXiv API for each sub-question (top papers each).
  • Filter out papers that are not relevant to the research topic.
  • Download PDFs, extract text via PyMuPDF.
  • Summarise methodology and key findings with Groq.
  • Retry transient failures with exponential backoff.
  • Append structured results to paper_results.
"""

from __future__ import annotations

import logging
import re
import tempfile
import time

import arxiv
import fitz  # PyMuPDF
import httpx
from langchain_core.messages import SystemMessage, HumanMessage
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import (
    LLM_TEMPERATURE_ANALYSIS,
    MAX_ARXIV_RESULTS_PER_QUERY,
    RETRY_ATTEMPTS,
    RETRY_MIN_WAIT,
    RETRY_MAX_WAIT,
)
from state import ResearchState
from utils import get_llm, parse_llm_json

logger = logging.getLogger(__name__)

SUMMARIZE_PROMPT = """You are an academic paper summarisation expert.
Given the following extracted text from a research paper, provide:
1. A concise summary (2-3 sentences)
2. Key findings as a JSON array of strings

Paper title: {title}

Extracted text (first 3000 chars):
{text}

Return your response in this exact JSON format:
{{"summary": "...", "key_findings": ["finding1", "finding2", ...]}}"""


# ── Relevance filtering ──────────────────────────────────────────────

# ArXiv categories relevant to AI/ML/NLP research
_AI_CATEGORIES = {
    "cs.CL", "cs.AI", "cs.LG", "cs.CV", "cs.IR", "cs.NE",
    "cs.MA", "cs.HC", "stat.ML", "eess.AS",
}


def _is_relevant(paper: arxiv.Result, topic: str, threshold: float = 0.25) -> bool:
    """Check if an ArXiv paper is relevant to the research topic.

    Uses two signals:
      1. Category match — does the paper belong to AI/ML categories?
      2. Keyword overlap — do topic keywords appear in the title/abstract?

    Returns True if the paper passes either check.
    """
    import re

    # Extract clean words, ignoring common stop words
    stop_words = {
        "the", "and", "for", "with", "from", "that", "this", "these", "those", 
        "are", "was", "were", "has", "have", "had", "recent", "advances", "in", 
        "of", "to", "an", "on", "at", "by", "how", "what", "which", "about"
    }
    
    topic_words = set(re.findall(r'\b[a-z0-9]+\b', topic.lower()))
    topic_words = {w for w in topic_words if w not in stop_words and len(w) > 2}
    
    # Expand plurals (e.g., llms -> llm)
    expanded_words = set(topic_words)
    for w in topic_words:
        if w.endswith("s") and len(w) > 3:
            expanded_words.add(w[:-1])
            
    if not expanded_words:
        return True  # Can't properly filter empty semantic topics
        
    text = f"{paper.title} {paper.summary}".lower()
    
    # Count matches using word boundaries
    matches = sum(1 for w in expanded_words if re.search(rf'\b{re.escape(w)}\b', text))

    # Check category overlap
    paper_categories = {cat for cat in (paper.categories or [])}
    if paper_categories & _AI_CATEGORIES:
        # Paper is in an AI category — only require 1 keyword match
        if matches >= 1:
            return True

    # For non-AI papers, require stronger keyword match
    # Calculate ratio relative to the original number of meaningful topic words
    return (matches / len(topic_words)) >= threshold


# ── PDF extraction ────────────────────────────────────────────────────

def _extract_pdf_text(pdf_path: str, max_chars: int = 3000) -> str:
    """Extract text from a PDF using PyMuPDF."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
            if len(text) >= max_chars:
                break
        doc.close()
        return text[:max_chars]
    except Exception as e:
        logger.warning("PDF extraction failed: %s", e)
        return ""


# ── Retry wrapper ─────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(RETRY_ATTEMPTS),
    wait=wait_exponential(min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
    reraise=True,
)
def _download_pdf(result: arxiv.Result, dirpath: str) -> str:
    """Download a paper PDF with retry on transient network errors."""
    return result.download_pdf(dirpath=dirpath)


# ── Query normalization & fallback helpers ────────────────────────────

_QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "these", "this", "those", "to", "was", "were", "what", "which", "who", "why",
    "with", "about", "across", "advances", "advancements", "announced", "announcements",
    "articles", "based", "breakthroughs", "capabilities", "companies", "communities",
    "contexts", "current", "definition", "deployments", "developments", "emerging",
    "including", "industry", "key", "labs", "latest", "launched", "major", "mechanisms",
    "mid", "milestones", "months", "most", "new", "notable", "occurred", "offerings",
    "open", "past", "performance", "present", "presented", "real", "recent", "research",
    "scholarly", "scope", "source", "state", "systems", "today", "up", "date", "using",
    "whitepapers", "world",
}


def _clean_keywords(text: str, max_terms: int = 5) -> str:
    """Convert a verbose natural-language prompt into concise ASCII search keywords."""
    normalized = (
        text.replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", " ")
        .replace("\u2014", " ")
        .replace("\u2018", " ")
        .replace("\u2019", " ")
        .replace("\u201c", " ")
        .replace("\u201d", " ")
    )
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", normalized)
    keywords: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        low = token.lower().strip("-")
        if not low or len(low) < 2:
            continue
        if low in _QUERY_STOP_WORDS:
            continue
        if re.fullmatch(r"20\d{2}", low):
            continue
        if low not in seen:
            seen.add(low)
            keywords.append(token)
        if len(keywords) >= max_terms:
            break
    return " ".join(keywords)


def _build_arxiv_queries(topic: str, sub_questions: list[str], max_queries: int = 2) -> list[str]:
    """Build deduplicated, keyword-focused queries to avoid arXiv rate limits."""
    queries: list[str] = []
    seen_norm: set[str] = set()

    candidates = [topic] + list(sub_questions or [])
    for candidate in candidates:
        cleaned = _clean_keywords(candidate)
        if not cleaned:
            continue
        norm = " ".join(sorted(cleaned.lower().split()))
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        queries.append(cleaned)
        if len(queries) >= max_queries:
            break

    if not queries and topic.strip():
        queries.append(topic.strip()[:120])
    return queries


def _reconstruct_openalex_abstract(inverted_index: dict | None) -> str:
    """Reconstruct plain text abstract from OpenAlex abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    words_by_pos: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            words_by_pos.append((pos, word))
    words_by_pos.sort(key=lambda item: item[0])
    return " ".join(word for _, word in words_by_pos)


def _search_openalex(query: str, max_results: int = 3) -> list[dict]:
    """Fallback academic paper search via OpenAlex when arXiv returns HTTP 429."""
    resp = httpx.get(
        "https://api.openalex.org/works",
        params={
            "search": query,
            "per-page": max_results,
            "filter": "has_abstract:true",
        },
        timeout=10.0,
    )
    resp.raise_for_status()
    works = resp.json().get("results", [])

    papers: list[dict] = []
    for work in works:
        title = (work.get("title") or "").strip()
        if not title:
            continue
        ids = work.get("ids") or {}
        primary_loc = work.get("primary_location") or {}
        paper_url = (
            ids.get("arxiv")
            or ids.get("doi")
            or primary_loc.get("landing_page_url")
            or work.get("id")
            or ""
        )
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        topics = [
            c.get("display_name")
            for c in (work.get("concepts") or [])[:3]
            if c.get("display_name")
        ]
        papers.append({
            "arxiv_id": paper_url,
            "title": title,
            "published": work.get("publication_date") or "",
            "categories": topics,
            "summary": abstract[:600] if abstract else "Abstract unavailable.",
            "key_findings": [],
        })
    return papers


def _fetch_arxiv_results(client: arxiv.Client, search: arxiv.Search) -> list[arxiv.Result]:
    """Fetch arXiv search results with controlled backoff on HTTP 429 / 5xx."""
    for attempt in range(2):
        try:
            return list(client.results(search))
        except arxiv.HTTPError as err:
            if err.status in (429, 500, 502, 503, 504) and attempt == 0:
                logger.warning("ArXiv HTTP %s; backing off 4s before retry", err.status)
                time.sleep(4)
                continue
            raise
    return []


# ── Main node ─────────────────────────────────────────────────────────

def paper_reader_node(state: ResearchState) -> dict:
    """LangGraph node: searches ArXiv (with OpenAlex fallback), extracts PDFs, and summarises."""

    llm = get_llm(temperature=LLM_TEMPERATURE_ANALYSIS)
    sub_questions = state.get("sub_questions", [])
    topic = state.get("topic", "")
    depth = state.get("depth", "quick")
    paper_results: list[dict] = list(state.get("paper_results", []))
    seen_ids: set[str] = {p.get("arxiv_id") for p in paper_results if p.get("arxiv_id")}
    errors: list[str] = list(state.get("errors", []))

    max_queries = 3 if depth == "deep" else 2
    queries = _build_arxiv_queries(topic, sub_questions, max_queries=max_queries)
    max_fetch = MAX_ARXIV_RESULTS_PER_QUERY * 2
    arxiv_client = arxiv.Client(page_size=max_fetch, delay_seconds=3.5, num_retries=0)

    arxiv_rate_limited = False

    for i, query in enumerate(queries):
        if arxiv_rate_limited:
            break
        try:
            logger.info("ArXiv search [%d/%d]: %s", i + 1, len(queries), query)

            search = arxiv.Search(
                query=query,
                max_results=max_fetch,
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Descending,
            )

            relevant_count = 0
            for result in _fetch_arxiv_results(arxiv_client, search):
                if result.entry_id and result.entry_id in seen_ids:
                    continue

                # ── Relevance filter ──────────────────────────────
                if not _is_relevant(result, topic):
                    logger.debug(
                        "Skipping irrelevant paper: %s (categories: %s)",
                        result.title,
                        result.categories,
                    )
                    continue

                if relevant_count >= MAX_ARXIV_RESULTS_PER_QUERY:
                    break
                relevant_count += 1
                if result.entry_id:
                    seen_ids.add(result.entry_id)

                paper_entry = {
                    "arxiv_id": result.entry_id,
                    "title": result.title,
                    "published": result.published.strftime("%Y-%m-%d") if result.published else "",
                    "categories": result.categories or [],
                    "summary": "",
                    "key_findings": [],
                }

                # Try to download and extract PDF text
                try:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        pdf_path = _download_pdf(result, dirpath=tmp_dir)
                        extracted_text = _extract_pdf_text(pdf_path)

                        if extracted_text:
                            response = llm.invoke([
                                SystemMessage(content="You are an academic research summariser."),
                                HumanMessage(content=SUMMARIZE_PROMPT.format(
                                    title=result.title,
                                    text=extracted_text,
                                )),
                            ])

                            parsed = parse_llm_json(response.content)
                            paper_entry["summary"] = parsed.get("summary", result.summary[:500])
                            paper_entry["key_findings"] = parsed.get("key_findings", [])
                        else:
                            paper_entry["summary"] = result.summary[:500]
                            paper_entry["key_findings"] = []

                except Exception as e:
                    logger.warning("PDF download/extract failed for %s: %s", result.title, e)
                    paper_entry["summary"] = result.summary[:500]
                    paper_entry["key_findings"] = []

                paper_results.append(paper_entry)

        except arxiv.HTTPError as e:
            if e.status == 429:
                arxiv_rate_limited = True
                logger.warning("ArXiv rate-limited (HTTP 429) on query %r; switching to OpenAlex fallback", query)
            else:
                error_msg = f"ArXiv HTTP {e.status} for query '{query}'"
                logger.warning(error_msg)
                errors.append(error_msg)
        except Exception as e:
            error_msg = f"ArXiv search failed for query '{query}': {e}"
            logger.warning(error_msg)
            errors.append(error_msg)

    if arxiv_rate_limited and queries:
        fallback_query = queries[0]
        try:
            fallback_papers = _search_openalex(fallback_query, max_results=MAX_ARXIV_RESULTS_PER_QUERY)
            added = 0
            for fp in fallback_papers:
                pid = fp.get("arxiv_id")
                if pid and pid in seen_ids:
                    continue
                if pid:
                    seen_ids.add(pid)
                paper_results.append(fp)
                added += 1
            if added == 0:
                errors.append("ArXiv rate-limited (HTTP 429) and fallback returned no papers.")
        except Exception as fallback_err:
            logger.warning("OpenAlex fallback failed: %s", fallback_err)
            errors.append("ArXiv rate-limited (HTTP 429); fallback academic search also failed.")

    logger.info("Paper reader collected %d relevant results", len(paper_results))
    return {
        "paper_results": paper_results,
        "errors": errors,
        "status": "paper_research",
    }
