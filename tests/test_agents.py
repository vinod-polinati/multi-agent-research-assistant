"""Tests for agent modules — paper relevance filtering and node contracts."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agents.paper_reader import (
    _build_arxiv_queries,
    _is_relevant,
    _reconstruct_openalex_abstract,
    paper_reader_node,
)
from agents.supervisor import supervisor_node
from agents.web_researcher import web_researcher_node
from graph import post_critic_router, post_paper_reader_router


class TestPaperRelevanceFilter:
    """Tests for the _is_relevant() function that filters arXiv papers."""

    def _make_paper(self, title: str, summary: str, categories: list[str]) -> MagicMock:
        """Create a mock arxiv.Result."""
        paper = MagicMock()
        paper.title = title
        paper.summary = summary
        paper.categories = categories
        return paper

    def test_relevant_ai_paper(self):
        paper = self._make_paper(
            title="Improving LLM Alignment via Steering Vectors",
            summary="We introduce a new method for aligning large language models...",
            categories=["cs.CL", "cs.AI"],
        )
        assert _is_relevant(paper, "Recent advances in LLMs") is True

    def test_irrelevant_astronomy_paper(self):
        paper = self._make_paper(
            title="TESS Planet Occurrence Rates",
            summary="We present a systematic search for planets around M dwarfs...",
            categories=["astro-ph.EP"],
        )
        assert _is_relevant(paper, "Recent advances in LLMs") is False

    def test_irrelevant_3d_reconstruction(self):
        paper = self._make_paper(
            title="VGG-T3: Offline Feed-Forward 3D Reconstruction",
            summary="We present a scalable 3D reconstruction model...",
            categories=["cs.CV"],
        )
        assert _is_relevant(paper, "Recent advances in LLMs") is False

    def test_medical_llm_paper_relevant(self):
        paper = self._make_paper(
            title="MediX-R1: Medical Multimodal LLM",
            summary="An RL framework for medical multimodal large language models...",
            categories=["cs.CL", "cs.CV"],
        )
        assert _is_relevant(paper, "Recent advances in LLMs") is True

    def test_cs_cv_but_mentions_llm(self):
        """A CV paper that genuinely discusses LLMs should pass."""
        paper = self._make_paper(
            title="Vision-Language Models for LLM-driven Reasoning",
            summary="We explore how large language models can be integrated...",
            categories=["cs.CV"],
        )
        # Even in cs.CV, keyword overlap with "LLMs" should make it relevant
        assert _is_relevant(paper, "Recent advances in LLMs") is True

    def test_empty_topic_passes_everything(self):
        """If topic has no meaningful keywords, don't filter anything."""
        paper = self._make_paper(
            title="Random Paper",
            summary="Random content...",
            categories=["math.CO"],
        )
        # Very short keywords get filtered out, so effectively no filtering
        assert _is_relevant(paper, "AI") is True

    def test_stat_ml_paper_relevant(self):
        paper = self._make_paper(
            title="Efficient Fine-tuning of LLMs",
            summary="Methods for efficient training of large language models...",
            categories=["stat.ML"],
        )
        assert _is_relevant(paper, "LLM training efficiency") is True


class TestGraphRouting:
    """Tests for conditional routing functions in graph.py."""

    def test_quick_mode_skips_critic(self, sample_state_with_results):
        sample_state_with_results["depth"] = "quick"
        assert post_paper_reader_router(sample_state_with_results) == "synthesizer"

    def test_deep_mode_runs_critic(self, sample_state_with_results):
        sample_state_with_results["depth"] = "deep"
        assert post_paper_reader_router(sample_state_with_results) == "critic"

    def test_critic_loops_back_when_score_low_and_follow_ups_exist(self, sample_state_with_results):
        sample_state_with_results["critique"]["quality_score"] = 5
        sample_state_with_results["iterations"] = 1
        sample_state_with_results["follow_up_queries"] = ["new query"]
        assert post_critic_router(sample_state_with_results) == "supervisor"

    def test_critic_synthesizes_when_no_follow_ups(self, sample_state_with_results):
        sample_state_with_results["critique"]["quality_score"] = 5
        sample_state_with_results["iterations"] = 1
        sample_state_with_results["follow_up_queries"] = []
        assert post_critic_router(sample_state_with_results) == "synthesizer"

    def test_critic_synthesizes_when_max_iterations_reached(self, sample_state_with_results):
        sample_state_with_results["critique"]["quality_score"] = 4
        sample_state_with_results["iterations"] = 2
        sample_state_with_results["follow_up_queries"] = ["new query"]
        assert post_critic_router(sample_state_with_results) == "synthesizer"


class TestResultAccumulation:
    """Tests that loop re-entry preserves and deduplicates prior results."""

    @patch("agents.supervisor.get_llm")
    def test_supervisor_reentry_preserves_existing_results(self, mock_get_llm, sample_state_with_results):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content='["follow-up question 1"]')
        mock_get_llm.return_value = mock_llm

        update = supervisor_node(sample_state_with_results)
        assert "web_results" not in update
        assert "paper_results" not in update
        assert update["iterations"] == 2
        assert update["follow_up_queries"] == []

    @patch("agents.web_researcher.TavilyClient")
    def test_web_researcher_accumulates_and_deduplicates(self, mock_tavily_cls, sample_state_with_results):
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [
                {"url": "https://example.com/llm-2026", "title": "Dup", "content": "dup", "score": 0.9},
                {"url": "https://example.com/new-result", "title": "New", "content": "fresh", "score": 0.8},
            ]
        }
        mock_tavily_cls.return_value = mock_client

        sample_state_with_results["sub_questions"] = ["new query"]
        update = web_researcher_node(sample_state_with_results)
        urls = [r["url"] for r in update["web_results"]]
        assert urls == ["https://example.com/llm-2026", "https://example.com/new-result"]


class TestArxivQueryAndRateLimitFallback:
    def test_build_arxiv_queries_cleans_unicode_and_fluff(self):
        topic = "recent advancements in Agentic AI"
        subs = [
            "What is the most up\u2011to\u2011date definition and scope of \u201cAgentic AI\u201d as presented in the latest 2026 scholarly articles?",
            "What major breakthroughs in Agentic AI safety mechanisms occurred in mid\u20112026?",
        ]
        queries = _build_arxiv_queries(topic, subs, max_queries=2)
        assert queries[0] == "Agentic AI"
        assert len(queries) == 2
        assert "2026" not in queries[1]
        assert "\u201c" not in queries[1]

    def test_reconstruct_openalex_abstract(self):
        idx = {"Agentic": [0], "AI": [1], "improves": [2], "planning.": [3]}
        assert _reconstruct_openalex_abstract(idx) == "Agentic AI improves planning."

    @patch("agents.paper_reader._search_openalex")
    @patch("agents.paper_reader._fetch_arxiv_results")
    @patch("agents.paper_reader.get_llm")
    def test_arxiv_429_stops_hammering_and_uses_openalex_fallback(
        self, mock_get_llm, mock_fetch, mock_openalex, sample_state_empty
    ):
        import arxiv

        mock_get_llm.return_value = MagicMock()
        mock_fetch.side_effect = arxiv.HTTPError("https://export.arxiv.org/api/query", 0, 429)
        mock_openalex.return_value = [
            {
                "arxiv_id": "https://doi.org/10.1000/agentic",
                "title": "Agentic AI Survey",
                "published": "2026-05-01",
                "categories": ["Artificial Intelligence"],
                "summary": "Survey of agentic architectures.",
                "key_findings": [],
            }
        ]

        sample_state_empty["topic"] = "Agentic AI"
        sample_state_empty["sub_questions"] = ["What is Agentic AI?", "Safety in Agentic AI?"]
        update = paper_reader_node(sample_state_empty)

        assert mock_fetch.call_count == 1
        assert mock_openalex.call_count == 1
        assert len(update["paper_results"]) == 1
        assert update["paper_results"][0]["title"] == "Agentic AI Survey"
        assert update["errors"] == []
