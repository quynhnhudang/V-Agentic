"""
test_llm.py
-----------
Offline tests for LLM provider configuration and the action node's
structured output. The LLM is a real ChatOpenAI talking to the in-process
FakeChatServer (see conftest.py), so LangChain's request building and
Pydantic parsing run exactly as in production, minus the network.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src import agent
from src.agent import _build_llm as real_build_llm  # captured before autouse patching
from src.agent import action_node
from src.config import Settings
from src.main import DispatchResponse
from src.schemas import NextBestAction

STATE: dict[str, Any] = {
    "user_query": "RTR-8891 is showing high packet loss, what should I do?",
    "equipment_id": "RTR-8891",
    "severity_label": "P2-High",
    "severity_confidence": 0.76,
}


def _settings(**overrides: Any) -> Settings:
    """Settings isolated from the developer's .env file."""
    return Settings(_env_file=None, openai_api_key="test-key", **overrides)


def _reply(**overrides: Any) -> str:
    action = {
        "summary": "Packet loss on SW-2210 uplink.",
        "resolution_steps": ["Inspect uplink port 3 optics.", "Check RTR-8891 CPU."],
        "safety_warnings": ["Wear ESD protection."],
        "severity": "P4-Low",
        "requires_human_escalation": False,
        **overrides,
    }
    return json.dumps({k: v for k, v in action.items() if v is not ...})


class TestProviderConfig:
    @pytest.mark.parametrize(
        "provider,expected",
        [
            ("groq", "https://api.groq.com/openai/v1"),
            ("openai", None),
            ("ollama", "http://localhost:11434/v1"),
        ],
    )
    def test_provider_default_base_url(self, provider: str, expected: str | None) -> None:
        assert _settings(llm_provider=provider).resolved_llm_base_url == expected

    def test_defaults_to_groq(self) -> None:
        settings = _settings()
        assert settings.llm_provider == "groq"
        assert settings.resolved_llm_base_url == "https://api.groq.com/openai/v1"

    def test_explicit_base_url_wins(self) -> None:
        settings = _settings(llm_provider="ollama", llm_base_url="http://gpu-box:11434/v1")
        assert settings.resolved_llm_base_url == "http://gpu-box:11434/v1"

    def test_empty_base_url_falls_back_to_provider(self) -> None:
        # `LLM_BASE_URL=` in .env arrives as an empty string.
        assert _settings(llm_base_url="").resolved_llm_base_url == "https://api.groq.com/openai/v1"

    def test_rejects_unknown_provider(self) -> None:
        with pytest.raises(ValueError):
            _settings(llm_provider="bedrock")

    def test_build_llm_uses_configured_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            agent, "settings", _settings(llm_provider="ollama", openai_model="llama3.1")
        )
        llm = real_build_llm(temperature=0.2)
        assert llm.openai_api_base == "http://localhost:11434/v1"
        assert llm.model_name == "llama3.1"
        assert llm.temperature == 0.2


class TestStructuredOutput:
    def test_default_request_uses_strict_json_schema(self, echo_llm) -> None:
        result = action_node(dict(STATE))
        assert "error" not in result

        response_format = echo_llm.requests[-1]["response_format"]
        assert response_format["type"] == "json_schema"
        spec = response_format["json_schema"]
        assert spec["name"] == "NextBestAction"
        assert spec["strict"] is True
        assert set(spec["schema"]["required"]) == set(NextBestAction.model_fields)
        assert spec["schema"]["additionalProperties"] is False

    @pytest.mark.parametrize(
        "method,request_marker",
        [
            ("json_schema", lambda body: body["response_format"]["type"] == "json_schema"),
            ("function_calling", lambda body: body["tools"][0]["function"]["name"] == "NextBestAction"),
            ("json_mode", lambda body: body["response_format"] == {"type": "json_object"}),
        ],
    )
    def test_every_method_yields_a_valid_decision(
        self, monkeypatch: pytest.MonkeyPatch, fake_llm, method: str, request_marker
    ) -> None:
        monkeypatch.setattr(agent.settings, "llm_structured_output_method", method)
        server = fake_llm(lambda _body: _reply())

        result = action_node(dict(STATE))

        assert "error" not in result
        assert request_marker(server.requests[-1])
        decision = NextBestAction.model_validate(result["final_decision"])
        assert decision.resolution_steps == ["Inspect uplink port 3 optics.", "Check RTR-8891 CPU."]
        assert decision.safety_warnings == ["Wear ESD protection."]

    def test_severity_always_comes_from_classifier(self, fake_llm) -> None:
        fake_llm(lambda _body: _reply(severity="P4-Low"))
        assert action_node(dict(STATE))["final_decision"]["severity"] == "P2-High"

    def test_llm_may_raise_escalation(self, fake_llm) -> None:
        fake_llm(lambda _body: _reply(requires_human_escalation=True))
        result = action_node(dict(STATE))
        assert "error" not in result
        assert result["final_decision"]["requires_human_escalation"] is True

    @pytest.mark.parametrize(
        "bad_reply",
        [
            _reply(resolution_steps=...),             # missing required field
            _reply(resolution_steps="reboot it"),     # wrong type
            "```json\n{\"summary\": \"fenced\"}\n```",  # not raw JSON
        ],
    )
    def test_invalid_output_falls_back_and_is_flagged(self, fake_llm, bad_reply: str) -> None:
        fake_llm(lambda _body: bad_reply)
        result = action_node(dict(STATE))
        assert result["error"].startswith("Action generation failed")
        assert result["final_decision"]["requires_human_escalation"] is True
        assert result["final_decision"]["severity"] == "P2-High"

    def test_telemetry_is_sent_to_the_llm(self, echo_llm) -> None:
        state = {**STATE, "telemetry_features": {"packet_loss_pct": 14.5}}
        action_node(state)
        assert json.loads(echo_llm.last_user_content)["telemetry_features"] == {"packet_loss_pct": 14.5}


class TestResponseModel:
    def test_dispatch_response_extends_next_best_action(self) -> None:
        action = NextBestAction.model_validate_json(_reply())
        response = DispatchResponse(**action.model_dump(), cache_hit=False, latency_ms=1.0)
        assert isinstance(response, NextBestAction)
        assert response.summary == action.summary
