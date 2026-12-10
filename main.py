"""
FastAPI application — endpoints for the Multi-Agent Research Assistant.

Endpoints:
  POST /research              → start a research job
  GET  /research/{id}/stream  → SSE status events
  GET  /research/{id}/report  → retrieve completed report
  POST /research/{id}/export  → download report as .md file
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sse_starlette.sse import EventSourceResponse

from config import MAX_TOPIC_LENGTH, MAX_CONCURRENT_JOBS, RATE_LIMIT, CORS_ORIGINS
from db import init_db, create_job, update_job, get_job, count_active_jobs, list_jobs, delete_job
from graph import build_graph
from utils import sanitize_input

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ── In-memory event queues & cancellation tracking per job ─────────────
_job_events: dict[str, asyncio.Queue] = {}
_job_tasks: dict[str, asyncio.Task] = {}
_cancelled_jobs: set[str] = set()


class _JobCancelledError(Exception):
    """Raised internally inside worker thread when a job is cancelled."""

# ── Rate limiting ─────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    init_db()
    # Compile graph once and reuse across all requests
    app.state.compiled_graph = build_graph()
    logger.info("Research graph compiled and ready")
    yield


from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Multi-Agent Research Assistant",
    version="2.0.0",
    lifespan=lifespan,
)

# Allow cross-origin requests (configure CORS_ORIGINS env var for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ORIGINS != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.limiter = limiter


# ── Rate limit error handler ─────────────────────────────────────────
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please try again later."},
    )


# ── Request / Response models ─────────────────────────────────────────
class ResearchRequest(BaseModel):
    topic: str
    depth: str = "quick"  # "quick" | "deep"


class JobCreatedResponse(BaseModel):
    job_id: str


# ── Background runner ─────────────────────────────────────────────────
STATUS_MESSAGES = {
    "pending": ("⏳ Waiting to start...", 5),
    "running": ("🚀 Starting research pipeline...", 5),
    "planning": ("🧠 Planning research strategy...", 10),
    "web_research": ("🔍 Searching the web...", 35),
    "paper_research": ("📄 Reading academic papers...", 60),
    "critiquing": ("🔎 Evaluating research quality...", 80),
    "synthesizing": ("✍️ Writing the report...", 90),
    "done": ("✅ Report complete!", 100),
    "failed": ("❌ Research failed.", 100),
    "cancelled": ("🛑 Research cancelled.", 100),
}

STATUS_TO_NODE = {
    "planning": "supervisor",
    "web_research": "web_researcher",
    "paper_research": "paper_reader",
    "critiquing": "critic",
    "synthesizing": "synthesizer",
}


def _cleanup_finished_queues() -> None:
    """Evict in-memory SSE queues for jobs that have already finished."""
    if len(_job_events) <= 100:
        return
    for jid in list(_job_events):
        job = get_job(jid)
        if not job or job["status"] in ("done", "failed", "cancelled"):
            _job_events.pop(jid, None)
            _cancelled_jobs.discard(jid)


def _build_event_details(state: dict) -> dict:
    """Extract lightweight live progress details from accumulated pipeline state."""
    return {
        "sub_questions": state.get("sub_questions", []),
        "web_count": len(state.get("web_results", [])),
        "paper_count": len(state.get("paper_results", [])),
        "iterations": state.get("iterations", 0),
        "critique": state.get("critique") or None,
        "follow_up_queries": state.get("follow_up_queries", []),
    }


async def _run_research(job_id: str, topic: str, depth: str, compiled_graph) -> None:
    """Run the LangGraph pipeline in a worker thread and push SSE events."""
    queue = _job_events.setdefault(job_id, asyncio.Queue())
    loop = asyncio.get_running_loop()
    start_time = time.time()

    initial_state = {
        "topic": topic,
        "depth": depth,
        "sub_questions": [],
        "web_results": [],
        "paper_results": [],
        "critique": {},
        "follow_up_queries": [],
        "iterations": 0,
        "errors": [],
        "final_report": "",
        "status": "planning",
    }

    def _emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def _execute_pipeline() -> dict:
        accumulated_state = dict(initial_state)
        last_status = None

        if job_id in _cancelled_jobs:
            raise _JobCancelledError()

        update_job(job_id, status="running")

        stream_iter = iter(compiled_graph.stream(initial_state))
        try:
            while True:
                if job_id in _cancelled_jobs:
                    raise _JobCancelledError()
                try:
                    step = next(stream_iter)
                except StopIteration:
                    break
                if job_id in _cancelled_jobs:
                    raise _JobCancelledError()
                # Each step is a dict of {node_name: state_update}
                for node_name, state_update in step.items():
                    if job_id in _cancelled_jobs:
                        raise _JobCancelledError()
                    accumulated_state.update(state_update)
                    current_status = state_update.get("status", last_status)
                    # Defer "done" until report and final state are persisted to DB
                    if current_status and current_status != last_status and current_status != "done":
                        msg, progress = STATUS_MESSAGES.get(
                            current_status,
                            (f"Working ({current_status})...", 50),
                        )
                        _emit({
                            "status": current_status,
                            "message": msg,
                            "progress": progress,
                            "node": node_name,
                            "details": _build_event_details(accumulated_state),
                        })
                        update_job(job_id, status=current_status)
                        last_status = current_status
        finally:
            if hasattr(stream_iter, "close"):
                stream_iter.close()

        if job_id in _cancelled_jobs:
            raise _JobCancelledError()

        return accumulated_state

    try:
        final_state = await asyncio.to_thread(_execute_pipeline)

        if job_id in _cancelled_jobs:
            raise _JobCancelledError()

        # ── Done ───────────────────────────────────────────────────────
        duration = time.time() - start_time
        report = final_state.get("final_report", "")

        update_job(
            job_id,
            status="done",
            report=report,
            state_json=final_state,
            duration_seconds=duration,
        )

        await queue.put({
            "status": "done",
            "message": "✅ Report complete!",
            "progress": 100,
            "details": _build_event_details(final_state),
        })

    except (_JobCancelledError, asyncio.CancelledError):
        duration = time.time() - start_time
        logger.info("Research job %s cancelled", job_id)
        update_job(job_id, status="cancelled", duration_seconds=duration)
        if job_id not in _cancelled_jobs:
            await queue.put({
                "status": "cancelled",
                "message": "🛑 Research cancelled.",
                "progress": 100,
            })

    except Exception as e:
        duration = time.time() - start_time
        logger.exception("Research job %s failed", job_id)
        update_job(job_id, status="failed", duration_seconds=duration)
        await queue.put({
            "status": "failed",
            "message": f"❌ Error: {e}",
            "progress": 100,
        })

    finally:
        _cancelled_jobs.discard(job_id)
        _job_tasks.pop(job_id, None)


# ── Endpoints ─────────────────────────────────────────────────────────
@app.post("/research", response_model=JobCreatedResponse)
@limiter.limit(RATE_LIMIT)
async def start_research(req: ResearchRequest, request: Request):
    """Create a research job, start the pipeline in the background."""
    if req.depth not in ("quick", "deep"):
        raise HTTPException(status_code=400, detail="depth must be 'quick' or 'deep'")

    # Sanitize and validate topic
    topic = sanitize_input(req.topic, max_length=MAX_TOPIC_LENGTH)
    if not topic:
        raise HTTPException(status_code=400, detail="topic must not be empty")

    # Check concurrent job limit
    active = count_active_jobs()
    if active >= MAX_CONCURRENT_JOBS:
        raise HTTPException(
            status_code=429,
            detail=f"Too many concurrent jobs ({active}/{MAX_CONCURRENT_JOBS}). Please try again later.",
        )

    _cleanup_finished_queues()
    job_id = create_job(topic, req.depth)
    _job_events[job_id] = asyncio.Queue()

    # Use graph compiled once at startup
    compiled_graph = request.app.state.compiled_graph
    task = asyncio.create_task(_run_research(job_id, topic, req.depth, compiled_graph))
    _job_tasks[job_id] = task
    logger.info("Started research job %s: topic=%r depth=%s", job_id, topic, req.depth)
    return {"job_id": job_id}


@app.get("/research")
async def get_research_history(limit: int = 20):
    """List recent research jobs (metadata only)."""
    safe_limit = min(max(limit, 1), 100)
    return {"jobs": list_jobs(limit=safe_limit)}


@app.post("/research/{job_id}/cancel")
async def cancel_research(job_id: str):
    """Cancel an in-progress research job to stop further agent calls."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] in ("done", "failed", "cancelled"):
        return {"job_id": job_id, "status": job["status"], "cancelled": False}

    _cancelled_jobs.add(job_id)
    update_job(job_id, status="cancelled")

    queue = _job_events.get(job_id)
    if queue is not None:
        await queue.put({
            "status": "cancelled",
            "message": "🛑 Research cancelled.",
            "progress": 100,
        })

    task = _job_tasks.get(job_id)
    if task and not task.done():
        task.cancel()

    logger.info("Cancellation requested for job %s", job_id)
    return {"job_id": job_id, "status": "cancelled", "cancelled": True}


@app.delete("/research/{job_id}")
async def remove_research_job(job_id: str):
    """Delete a research job (cancelling it first if still active)."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] not in ("done", "failed", "cancelled"):
        _cancelled_jobs.add(job_id)
        queue = _job_events.pop(job_id, None)
        if queue is not None:
            await queue.put({
                "status": "cancelled",
                "message": "🛑 Research cancelled.",
                "progress": 100,
            })
        task = _job_tasks.get(job_id)
        if task and not task.done():
            task.cancel()

    _job_events.pop(job_id, None)
    deleted = delete_job(job_id)
    export_path = REPORTS_DIR / f"report_{job_id[:8]}.md"
    if export_path.exists():
        export_path.unlink(missing_ok=True)
    return {"deleted": deleted, "job_id": job_id}


@app.get("/research/{job_id}/stream")
async def stream_events(job_id: str):
    """SSE endpoint — streams agent status events in real time."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] in ("done", "failed", "cancelled") and job_id not in _job_events:
        msg, progress = STATUS_MESSAGES[job["status"]]

        async def terminal_event():
            yield {
                "event": "status",
                "data": json.dumps({
                    "status": job["status"],
                    "message": msg,
                    "progress": progress,
                }),
            }

        return EventSourceResponse(terminal_event())

    queue = _job_events.setdefault(job_id, asyncio.Queue())

    async def event_generator():
        if queue.empty() and job["status"] in STATUS_MESSAGES:
            msg, progress = STATUS_MESSAGES[job["status"]]
            snapshot = {
                "status": job["status"],
                "message": msg,
                "progress": progress,
            }
            if job["status"] in STATUS_TO_NODE:
                snapshot["node"] = STATUS_TO_NODE[job["status"]]
            yield {"event": "status", "data": json.dumps(snapshot)}

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
                yield {"event": "status", "data": json.dumps(event)}
                if event.get("status") in ("done", "failed", "cancelled"):
                    _job_events.pop(job_id, None)
                    break
            except asyncio.TimeoutError:
                yield {"event": "ping", "data": "keepalive"}

    return EventSourceResponse(event_generator())


@app.get("/research/{job_id}/report")
async def get_report(job_id: str):
    """Return the completed report or 202 if still in progress."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] == "cancelled":
        raise HTTPException(status_code=409, detail="Research job was cancelled")

    if job["status"] not in ("done", "failed"):
        return JSONResponse(
            status_code=202,
            content={"status": job["status"], "message": "Research in progress"},
        )

    state = job.get("state_json") or {}
    web_results = state.get("web_results", [])
    paper_results = state.get("paper_results", [])
    return {
        "markdown": job.get("report", ""),
        "metadata": {
            "topic": job["topic"],
            "depth": job["depth"],
            "iterations": state.get("iterations", 1),
            "sources_count": len(web_results) + len(paper_results),
            "errors": state.get("errors", []),
            "duration_seconds": job.get("duration_seconds"),
        },
        "sources": {
            "web": web_results,
            "papers": paper_results,
        },
    }


@app.post("/research/{job_id}/export")
async def export_report(job_id: str):
    """Download the report as a .md file."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done" or not job.get("report"):
        raise HTTPException(status_code=400, detail="Report not ready")

    filename = f"report_{job_id[:8]}.md"
    filepath = REPORTS_DIR / filename
    filepath.write_text(job["report"], encoding="utf-8")

    return FileResponse(
        path=str(filepath),
        filename=filename,
        media_type="text/markdown",
    )


# ── Serve frontend ────────────────────────────────────────────────────
app.mount("/", StaticFiles(directory="static", html=True), name="static")
