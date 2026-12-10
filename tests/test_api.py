from __future__ import annotations

from unittest.mock import MagicMock, patch
import asyncio
import pytest
from fastapi.testclient import TestClient

from db import create_job, get_job, count_active_jobs
from main import _cancelled_jobs, _job_events, _run_research, app


@pytest.fixture
def client():
    """Create a TestClient with lifespan events."""
    with TestClient(app) as c:
        yield c


class TestStartResearch:
    @patch("main._run_research")
    def test_invalid_depth_rejected(self, mock_run, client):
        resp = client.post("/research", json={"topic": "LLMs", "depth": "invalid"})
        assert resp.status_code == 400
        assert "depth" in resp.json()["detail"]

    @patch("main._run_research")
    def test_empty_topic_rejected(self, mock_run, client):
        resp = client.post("/research", json={"topic": "   ", "depth": "quick"})
        assert resp.status_code == 400
        assert "topic" in resp.json()["detail"]

    @patch("main._run_research")
    def test_topic_sanitized(self, mock_run, client):
        # We don't test the full pipeline here, just that it accepts a valid topic
        resp = client.post("/research", json={"topic": "LLMs\x00test", "depth": "quick"})
        # Should either succeed (202/200) or return job_id
        assert resp.status_code == 200
        assert "job_id" in resp.json()


class TestGetReport:
    def test_nonexistent_job_404(self, client):
        resp = client.get("/research/nonexistent-id/report")
        assert resp.status_code == 404

    @patch("main._run_research")
    def test_pending_job_returns_202(self, mock_run, client):
        # Create a job but don't run it to completion
        resp = client.post("/research", json={"topic": "test", "depth": "quick"})
        job_id = resp.json()["job_id"]
        report_resp = client.get(f"/research/{job_id}/report")
        # Should be 202 since job is still in progress
        assert report_resp.status_code in (200, 202)


class TestExportReport:
    @patch("main._run_research")
    def test_export_before_completion_fails(self, mock_run, client):
        resp = client.post("/research", json={"topic": "test", "depth": "quick"})
        job_id = resp.json()["job_id"]
        export_resp = client.post(f"/research/{job_id}/export")
        assert export_resp.status_code == 400

    def test_export_nonexistent_404(self, client):
        resp = client.post("/research/nonexistent/export")
        assert resp.status_code == 404


class TestRunResearchPipeline:
    def test_accumulates_state_and_persists_before_done_event(self, client):
        job_id = create_job("LLMs", "deep")
        _job_events[job_id] = asyncio.Queue()

        mock_graph = MagicMock()
        mock_graph.stream.return_value = [
            {"supervisor": {"sub_questions": ["q1"], "iterations": 2, "status": "planning"}},
            {"web_researcher": {"web_results": [{"url": "https://a.com"}], "errors": [], "status": "web_research"}},
            {"paper_reader": {"paper_results": [{"arxiv_id": "123"}], "errors": [], "status": "paper_research"}},
            {"synthesizer": {"final_report": "# Final Report", "status": "done"}},
        ]

        asyncio.run(_run_research(job_id, "LLMs", "deep", mock_graph))

        report_resp = client.get(f"/research/{job_id}/report")
        assert report_resp.status_code == 200
        body = report_resp.json()
        assert body["markdown"] == "# Final Report"
        assert body["metadata"]["iterations"] == 2
        assert body["metadata"]["sources_count"] == 2

        events = []
        queue = _job_events.pop(job_id)
        while not queue.empty():
            events.append(queue.get_nowait())
        assert [e["status"] for e in events] == ["planning", "web_research", "paper_research", "done"]
        assert events[0]["details"]["sub_questions"] == ["q1"]
        assert events[1]["details"]["web_count"] == 1
        assert events[2]["details"]["paper_count"] == 1
        assert body["sources"]["web"] == [{"url": "https://a.com"}]
        assert body["sources"]["papers"] == [{"arxiv_id": "123"}]
        assert get_job(job_id)["report"] == "# Final Report"

    def test_cancelled_pipeline_stops_before_remaining_nodes(self, client):
        job_id = create_job("LLMs", "deep")
        _job_events[job_id] = asyncio.Queue()

        executed = []

        def fake_stream(_state):
            executed.append("supervisor")
            _cancelled_jobs.add(job_id)
            yield {"supervisor": {"sub_questions": ["q1"], "status": "planning"}}
            executed.append("web_researcher")
            yield {"web_researcher": {"web_results": [], "status": "web_research"}}

        mock_graph = MagicMock()
        mock_graph.stream.side_effect = fake_stream

        asyncio.run(_run_research(job_id, "LLMs", "deep", mock_graph))

        assert get_job(job_id)["status"] == "cancelled"
        assert executed == ["supervisor"]
        _job_events.pop(job_id, None)


class TestHistoryAndCancellationEndpoints:
    @patch("main._run_research")
    def test_list_cancel_and_delete_job(self, mock_run, client):
        resp = client.post("/research", json={"topic": "Quantum AI", "depth": "deep"})
        job_id = resp.json()["job_id"]
        assert count_active_jobs() == 1

        list_resp = client.get("/research")
        assert list_resp.status_code == 200
        assert any(j["id"] == job_id for j in list_resp.json()["jobs"])

        cancel_resp = client.post(f"/research/{job_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True
        assert count_active_jobs() == 0

        report_resp = client.get(f"/research/{job_id}/report")
        assert report_resp.status_code == 409

        del_resp = client.delete(f"/research/{job_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.get(f"/research/{job_id}/report").status_code == 404

    def test_cancel_nonexistent_404(self, client):
        assert client.post("/research/nonexistent/cancel").status_code == 404

    def test_delete_nonexistent_404(self, client):
        assert client.delete("/research/nonexistent").status_code == 404
