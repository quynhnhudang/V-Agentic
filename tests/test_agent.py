"""
test_agent.py
-------------
Unit tests for the agent graph: entity regex extraction, router
decisioning, severity feature engineering, and the PyTorch severity
classifier. Everything runs offline: Neo4j and the LLM are replaced by
the fakes in conftest.py.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from src.agent import (
    FieldOpsState,
    build_telemetry_features,
    escalation_node,
    extract_entities_node,
    route_decision,
    router_node,
    run_agent,
    severity_classification_node,
)
from src.models.severity_model import (
    SeverityLabel,
    SeverityPredictor,
    TelemetryFeatures,
)


class TestEntityExtraction:
    def test_extracts_cell_tower_id(self) -> None:
        state: FieldOpsState = {"user_query": "CELL-TWR-1042 is showing signal loss"}
        result = extract_entities_node(state)
        assert result["equipment_id"] == "CELL-TWR-1042"

    def test_extracts_router_id_case_insensitive(self) -> None:
        state: FieldOpsState = {"user_query": "router rtr-8891 seems overloaded"}
        result = extract_entities_node(state)
        assert result["equipment_id"] == "RTR-8891"


class TestRouter:
    def test_routes_to_escalate_on_safety_keyword(self) -> None:
        state: FieldOpsState = {
            "user_query": "there is a fire near SW-2210",
            "equipment_id": "SW-2210",
        }
        result = router_node(state)
        assert result["route"] == "escalate"

    def test_routes_to_escalate_when_no_equipment_id(self) -> None:
        state: FieldOpsState = {"user_query": "something is broken", "equipment_id": None}
        result = router_node(state)
        assert result["route"] == "escalate"

    def test_routes_to_auto_resolve_for_normal_query(self) -> None:
        state: FieldOpsState = {
            "user_query": "RTR-8891 is showing high packet loss",
            "equipment_id": "RTR-8891",
        }
        result = router_node(state)
        assert result["route"] == "auto_resolve"

    def test_route_decision_reads_state(self) -> None:
        assert route_decision({"route": "escalate"}) == "escalate"
        assert route_decision({"route": "auto_resolve"}) == "auto_resolve"


class TestEscalationNode:
    def test_produces_human_escalation_payload(self) -> None:
        state: FieldOpsState = {"user_query": "fire near tower", "route": "escalate"}
        result = escalation_node(state)
        decision = result["final_decision"]
        assert decision["requires_human_escalation"] is True
        assert "resolution_steps" in decision
        assert "safety_warnings" in decision


class TestSeverityPredictor:
    @pytest.mark.parametrize(
        "packet_loss,expected_min_severity",
        [
            (0.5, SeverityLabel.P4_LOW),
            (25.0, SeverityLabel.P1_CRITICAL),
        ],
    )
    def test_severity_scales_with_packet_loss(
        self, packet_loss: float, expected_min_severity: SeverityLabel
    ) -> None:
        predictor = SeverityPredictor()
        features = TelemetryFeatures(packet_loss_pct=packet_loss)
        label, confidence = predictor.predict(features)
        assert label == expected_min_severity
        assert 0.0 <= confidence <= 1.0


def _context(root: dict[str, Any], downstream: list[dict[str, Any]]) -> dict[str, Any]:
    return {"root_id": "X", "root_telemetry": root, "downstream_impact": downstream}


class TestTelemetryFeatures:
    def test_combines_root_with_worst_case_downstream(self) -> None:
        context = _context(
            {"cpu_load_pct": 92.0, "latency_ms": 340.0, "signal_strength_dbm": -80.0},
            [
                {"packet_loss_pct": 14.5, "temperature_c": 78.0, "latency_ms": 10.0},
                {"packet_loss_pct": 0.2, "cpu_load_pct": 99.0, "signal_strength_dbm": -105.0},
            ],
        )
        features = build_telemetry_features(context)
        assert features == TelemetryFeatures(
            signal_strength_dbm=-105.0,  # min (weakest) signal
            packet_loss_pct=14.5,        # max
            latency_ms=340.0,            # root beats downstream
            cpu_load_pct=99.0,           # downstream beats root
            temperature_celsius=78.0,
        )

    def test_missing_values_fall_back_to_defaults(self) -> None:
        context = _context(
            {"packet_loss_pct": None, "latency_ms": math.nan, "cpu_load_pct": True},
            [{"temperature_c": "hot"}],
        )
        assert build_telemetry_features(context) == TelemetryFeatures()

    def test_empty_context_uses_defaults(self) -> None:
        assert build_telemetry_features({}) == TelemetryFeatures()

    def test_root_only_metrics_are_used(self) -> None:
        features = build_telemetry_features(_context({"packet_loss_pct": 22.1}, []))
        assert features.packet_loss_pct == 22.1

    def test_node_reports_features_and_severity(self) -> None:
        context = _context({"latency_ms": 340.0}, [{"packet_loss_pct": 14.5}])
        result = severity_classification_node({"user_query": "q", "graph_context": context})
        assert result["severity_label"] == SeverityLabel.P2_HIGH.value
        assert result["telemetry_features"]["packet_loss_pct"] == 14.5
        assert result["telemetry_features"]["latency_ms"] == 340.0


class TestRtr8891Acceptance:
    """
    End-to-end through the compiled graph using the real ETL output of
    data/mock_telemetry.csv (via a fake Neo4j) and a fake LLM.
    """

    QUERY = "RTR-8891 is showing high packet loss, what should I do?"

    def test_graph_context_carries_all_metrics(self, fake_graph) -> None:
        (context,) = fake_graph.get_downstream_impact("RTR-8891")
        assert context["root_telemetry"]["latency_ms"] == 340.0
        downstream = {d["equipment_id"]: d for d in context["downstream_impact"]}
        assert downstream["SW-2210"]["packet_loss_pct"] == 14.5
        assert downstream["SW-2210"]["temperature_c"] == 78.0

    def test_query_is_high_or_critical_not_low(self, fake_graph, echo_llm) -> None:
        result = run_agent(self.QUERY)
        assert result.decision["severity"] in {"P2-High", "P1-Critical"}
        assert result.cacheable

        assert '"packet_loss_pct": 14.5' in echo_llm.last_user_content  # telemetry reached the LLM
