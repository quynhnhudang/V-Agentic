"""
test_dispatch.py
----------------
Offline tests for the gateway's caching rules: fallback / degraded agent
results must never be written to Redis, while clean results are cached.
Redis is replaced by a MagicMock; Neo4j and the LLM by conftest fakes.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src import main
from src.agent import AgentResult, action_node, run_agent

QUERY = "RTR-8891 is showing high packet loss, what should I do?"

GOOD_DECISION: dict[str, Any] = {
    "summary": "Packet loss on SW-2210 uplink.",
    "resolution_steps": ["Reseat the uplink optic."],
    "safety_warnings": [],
    "severity": "P2-High",
    "requires_human_escalation": False,
}


@pytest.fixture
def cache(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the Redis-backed cache with an always-miss mock."""
    mock = MagicMock()
    mock.get.return_value = None
    monkeypatch.setattr(main, "dispatch_cache", mock)
    return mock


@pytest.fixture
def client() -> TestClient:
    # Not used as a context manager, so the lifespan (Neo4j connect) never runs.
    return TestClient(main.app)


def _post(client: TestClient) -> Any:
    return client.post("/api/v1/dispatch", json={"query_text": QUERY})


class TestActionNodeFallback:
    def test_llm_failure_returns_fallback_and_flags_error(self, failing_llm) -> None:
        result = action_node({"user_query": QUERY, "severity_label": "P2-High"})
        assert result["final_decision"]["requires_human_escalation"] is True
        assert result["final_decision"]["severity"] == "P2-High"
        assert "Action generation failed" in result["error"]

    def test_unparseable_llm_output_flags_error(self, fake_llm) -> None:
        fake_llm(lambda _body: "Sorry, I can't help with that.")
        result = action_node({"user_query": QUERY, "severity_label": "P2-High"})
        assert result["error"]
        assert result["final_decision"]["requires_human_escalation"] is True

    def test_success_has_no_error(self, echo_llm) -> None:
        result = action_node({"user_query": QUERY, "equipment_id": "RTR-8891", "severity_label": "P2-High"})
        assert "error" not in result


class TestRunAgentCacheability:
    def test_llm_outage_is_not_cacheable(self, fake_graph, failing_llm) -> None:
        result = run_agent(QUERY)
        assert result.decision["requires_human_escalation"] is True
        assert not result.cacheable

    def test_neo4j_outage_is_not_cacheable(self, echo_llm) -> None:
        # Default conftest Neo4j fake always raises.
        assert not run_agent(QUERY).cacheable

    def test_clean_run_is_cacheable(self, fake_graph, echo_llm) -> None:
        assert run_agent(QUERY).cacheable

    def test_safety_escalation_is_cacheable(self) -> None:
        # Deterministic escalation (no LLM, no Neo4j) is a valid answer.
        assert run_agent("there is a fire at SW-2210").cacheable


class TestDispatchCaching:
    def test_fallback_payload_is_not_cached(self, client, cache, fake_graph, failing_llm) -> None:
        response = _post(client)
        assert response.status_code == 200
        assert response.json()["requires_human_escalation"] is True
        cache.set.assert_not_called()

    def test_clean_result_is_cached(self, client, cache, fake_graph, echo_llm) -> None:
        response = _post(client)
        assert response.status_code == 200
        assert response.json()["cache_hit"] is False
        cache.set.assert_called_once()
        query, payload, _ttl = cache.set.call_args.args
        assert query == QUERY
        assert payload["severity"] in {"P2-High", "P1-Critical"}

    def test_malformed_decision_is_502_and_not_cached(
        self, client, cache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "run_agent", lambda _q: AgentResult(decision={"summary": "x"}))
        response = _post(client)
        assert response.status_code == 502
        cache.set.assert_not_called()

    def test_cache_hit_skips_agent(self, client, cache, monkeypatch: pytest.MonkeyPatch) -> None:
        cache.get.return_value = GOOD_DECISION
        agent_spy = MagicMock()
        monkeypatch.setattr(main, "run_agent", agent_spy)

        response = _post(client)

        assert response.status_code == 200
        assert response.json()["cache_hit"] is True
        agent_spy.assert_not_called()
        cache.set.assert_not_called()

    def test_corrupt_cache_entry_falls_through_to_agent(
        self, client, cache, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache.get.return_value = {"unexpected": "shape"}
        monkeypatch.setattr(main, "run_agent", lambda _q: AgentResult(decision=dict(GOOD_DECISION)))
        response = _post(client)
        assert response.status_code == 200
        assert response.json()["cache_hit"] is False
