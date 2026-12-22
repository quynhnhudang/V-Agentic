"""
conftest.py
-----------
Shared offline test doubles: a fake Neo4j client backed by the mock
telemetry CSV (run through the real ETL record builder), and a fake
OpenAI-compatible chat endpoint. The latter is served in-process through
`httpx.MockTransport` to a *real* ChatOpenAI client, so LangChain's
structured-output request building and parsing are exercised for real.

Two autouse safety nets make sure no test can reach the network by
accident: unless a test patches them, building an LLM or querying Neo4j
from the agent raises immediately.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_openai import ChatOpenAI

from src import agent
from src.etl import build_equipment_records, clean, extract
from src.graph_db.neo4j_client import Neo4jClient

MOCK_CSV = Path(__file__).resolve().parent.parent / "data" / "mock_telemetry.csv"


class FakeNeo4jClient:
    """In-memory stand-in for Neo4jClient.get_downstream_impact."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._by_id = {r["equipment_id"]: r for r in records}
        self._children: dict[str, list[str]] = defaultdict(list)
        for r in records:
            if r["parent_id"]:
                self._children[r["parent_id"]].append(r["equipment_id"])

    def _node(self, equipment_id: str) -> dict[str, Any]:
        record = self._by_id[equipment_id]
        return {
            "equipment_id": equipment_id,
            "equipment_type": record["equipment_type"],
            "site_name": record["site_name"],
            **record["metrics"],
        }

    def get_downstream_impact(self, equipment_id: str, max_depth: int = 3) -> list[dict[str, Any]]:
        if equipment_id not in self._by_id:
            return []
        downstream: list[dict[str, Any]] = []
        frontier = [equipment_id]
        for _ in range(max_depth):
            frontier = [child for node in frontier for child in self._children[node]]
            downstream.extend(self._node(child) for child in frontier)
        # Reuse the real formatter so tests exercise the production shape.
        return [Neo4jClient._format_impact_record(self._node(equipment_id), downstream)]


class FailingNeo4jClient:
    """Neo4j stand-in that always fails, like an unreachable database."""

    def get_downstream_impact(self, equipment_id: str, max_depth: int = 3) -> list[dict[str, Any]]:
        raise RuntimeError("Neo4j unavailable")


def echo_action_reply(body: dict[str, Any]) -> str:
    """
    Default fake-LLM reply: a valid NextBestAction for the request. It
    deliberately reports severity "P4-Low" so tests can prove the agent
    overrides the LLM's severity with the classifier's.
    """
    payload = json.loads(body["messages"][-1]["content"])
    return json.dumps(
        {
            "summary": f"Issue on {payload['equipment_id']}.",
            "resolution_steps": ["Check uplink port 3 on SW-2210."],
            "safety_warnings": [],
            "severity": "P4-Low",
            "requires_human_escalation": False,
        }
    )


class FakeChatServer:
    """
    In-process stand-in for an OpenAI-compatible `/chat/completions` API.

    Records every request body. Replies with `reply(body)` as the message
    content, or as tool-call arguments when the request offers tools
    (function_calling mode). A non-200 `status` simulates a provider outage.
    """

    def __init__(
        self,
        reply: Callable[[dict[str, Any]], str] = echo_action_reply,
        status: int = 200,
    ) -> None:
        self.reply = reply
        self.status = status
        self.requests: list[dict[str, Any]] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "provider unavailable"}})

        content = self.reply(body)
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if body.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": body["tools"][0]["function"]["name"],
                            "arguments": content,
                        },
                    }
                ],
            }
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if body.get("tools") else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    def build_llm(self, temperature: float = 0.0) -> ChatOpenAI:
        """Drop-in replacement for agent._build_llm, wired to this fake server."""
        return ChatOpenAI(
            model="test-model",
            api_key="test-key",
            base_url="http://fake-llm.test/v1",
            temperature=temperature,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self._handle)),
        )

    @property
    def last_user_content(self) -> str:
        return self.requests[-1]["messages"][-1]["content"]


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail fast if a test would build a real LLM or query a real Neo4j."""

    def _no_llm(temperature: float = 0.0) -> Any:
        raise AssertionError("Test tried to build a real LLM; patch agent._build_llm.")

    monkeypatch.setattr(agent, "_build_llm", _no_llm)
    monkeypatch.setattr(agent, "neo4j_client", FailingNeo4jClient())


@pytest.fixture(scope="session")
def equipment_records() -> list[dict[str, Any]]:
    """ETL'd equipment records from the bundled mock telemetry CSV."""
    return build_equipment_records(clean(extract(MOCK_CSV)))


@pytest.fixture
def fake_graph(monkeypatch: pytest.MonkeyPatch, equipment_records: list[dict[str, Any]]) -> FakeNeo4jClient:
    """Patch the agent's Neo4j client with the CSV-backed fake."""
    client = FakeNeo4jClient(equipment_records)
    monkeypatch.setattr(agent, "neo4j_client", client)
    return client


def _install(monkeypatch: pytest.MonkeyPatch, server: FakeChatServer) -> FakeChatServer:
    monkeypatch.setattr(agent, "_build_llm", server.build_llm)
    return server


@pytest.fixture
def echo_llm(monkeypatch: pytest.MonkeyPatch) -> FakeChatServer:
    """LLM that answers every action request with a valid NextBestAction."""
    return _install(monkeypatch, FakeChatServer())


@pytest.fixture
def failing_llm(monkeypatch: pytest.MonkeyPatch) -> FakeChatServer:
    """LLM provider that is down (HTTP 503 on every call)."""
    return _install(monkeypatch, FakeChatServer(status=503))


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeChatServer]:
    """Factory: install a fake LLM with a custom reply function."""

    def factory(reply: Callable[[dict[str, Any]], str]) -> FakeChatServer:
        return _install(monkeypatch, FakeChatServer(reply=reply))

    return factory
