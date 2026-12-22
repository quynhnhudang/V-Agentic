"""
test_etl.py
-----------
Offline tests for the telemetry ETL and the Neo4j client's write/read
shaping. Neo4j is mocked; no database is required.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.etl import (
    METRIC_PROPERTY_MAP,
    build_equipment_records,
    clean,
    extract,
    load_to_neo4j,
)
from src.graph_db.neo4j_client import (
    _NODE_UPSERT_CYPHER,
    TELEMETRY_PROPERTIES,
    Neo4jClient,
    _node_params,
)
from tests.conftest import MOCK_CSV


def _by_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["equipment_id"]: r for r in records}


def _row(ts: str, equipment_id: str, metric: str, value: float, parent: str = "") -> dict[str, Any]:
    return {
        "timestamp": ts,
        "equipment_id": equipment_id,
        "equipment_type": "Switch",
        "parent_id": parent,
        "site_name": "Test-Site",
        "metric_name": metric,
        "metric_value": value,
        "unit": "x",
        "raw_log_message": f"{metric}={value}",
    }


class TestBuildEquipmentRecords:
    def test_one_record_per_equipment(self, equipment_records: list[dict[str, Any]]) -> None:
        assert len(equipment_records) == 7
        assert len({r["equipment_id"] for r in equipment_records}) == 7

    def test_keeps_every_metric_not_just_latest_row(
        self, equipment_records: list[dict[str, Any]]
    ) -> None:
        # SW-2210's packet loss (08:01) must survive its later temperature reading (08:03).
        sw = _by_id(equipment_records)["SW-2210"]
        assert sw["metrics"] == {"packet_loss_pct": 14.5, "temperature_c": 78.0}

    def test_root_router_metrics(self, equipment_records: list[dict[str, Any]]) -> None:
        rtr = _by_id(equipment_records)["RTR-8891"]
        assert rtr["metrics"] == {"cpu_load_pct": 92.0, "latency_ms": 340.0}
        assert rtr["parent_id"] == "CELL-TWR-1042"
        assert rtr["last_seen"] == "2026-07-27T08:04:00Z"

    def test_latest_value_wins_per_metric(self) -> None:
        df = clean(
            pd.DataFrame(
                [
                    _row("2026-01-01T00:02:00Z", "SW-1", "packet_loss", 9.0),
                    _row("2026-01-01T00:01:00Z", "SW-1", "packet_loss", 1.0),
                    _row("2026-01-01T00:03:00Z", "SW-1", "temperature", 50.0),
                ]
            )
        )
        (record,) = build_equipment_records(df)
        assert record["metrics"] == {"packet_loss_pct": 9.0, "temperature_c": 50.0}
        assert record["last_seen"] == "2026-01-01T00:03:00Z"

    def test_unknown_metric_skipped_but_node_kept(self) -> None:
        df = clean(pd.DataFrame([_row("2026-01-01T00:00:00Z", "SW-9", "fan_rpm", 3000.0)]))
        (record,) = build_equipment_records(df)
        assert record["equipment_id"] == "SW-9"
        assert record["metrics"] == {}

    def test_is_deterministic(self, equipment_records: list[dict[str, Any]]) -> None:
        assert build_equipment_records(clean(extract(MOCK_CSV))) == equipment_records

    def test_metric_map_targets_known_properties(self) -> None:
        assert set(METRIC_PROPERTY_MAP.values()) <= set(TELEMETRY_PROPERTIES)


class TestLoadToNeo4j:
    def test_upserts_each_equipment_once(self, equipment_records: list[dict[str, Any]]) -> None:
        client = MagicMock()
        loaded = load_to_neo4j(clean(extract(MOCK_CSV)), client)

        assert loaded == 7
        client.ensure_constraints.assert_called_once()
        upserted = [c.args[0] for c in client.upsert_equipment_node_basic.call_args_list]
        assert upserted == equipment_records

    def test_continues_after_a_failed_row(self, equipment_records: list[dict[str, Any]]) -> None:
        client = MagicMock()
        client.upsert_equipment_node_basic.side_effect = [RuntimeError("boom")] + [None] * 6
        assert load_to_neo4j(clean(extract(MOCK_CSV)), client) == 6


def _client_with_mock_session() -> tuple[Neo4jClient, MagicMock]:
    client = Neo4jClient(uri="bolt://unused:7687", user="u", password="p")
    client._driver = MagicMock()  # connect() is a no-op once a driver exists
    session = client._driver.session.return_value.__enter__.return_value
    return client, session


class TestNeo4jWrites:
    def test_upsert_is_idempotent_merge_with_all_metrics(self) -> None:
        assert "MERGE (n:Equipment {equipment_id: $equipment_id})" in _NODE_UPSERT_CYPHER
        assert "n += $metrics" in _NODE_UPSERT_CYPHER
        assert "REMOVE n.last_metric_name" in _NODE_UPSERT_CYPHER

    def test_node_params_only_pass_known_metrics(self) -> None:
        params = _node_params(
            {
                "equipment_id": "SW-1",
                "equipment_type": "Switch",
                "site_name": "S",
                "metrics": {"packet_loss_pct": 3, "evil_prop": 1.0, "latency_ms": None},
            }
        )
        assert params["metrics"] == {"packet_loss_pct": 3.0}

    def test_basic_upsert_writes_node_then_edge(
        self, equipment_records: list[dict[str, Any]]
    ) -> None:
        client, session = _client_with_mock_session()
        client.upsert_equipment_node_basic(_by_id(equipment_records)["SW-2210"])

        assert session.run.call_count == 2
        node_cypher, node_params = session.run.call_args_list[0].args
        assert node_cypher == _NODE_UPSERT_CYPHER
        assert node_params["metrics"] == {"packet_loss_pct": 14.5, "temperature_c": 78.0}
        edge_cypher, edge_params = session.run.call_args_list[1].args
        assert "MERGE (p)-[:FEEDS_INTO]->(n)" in edge_cypher
        assert edge_params == {"equipment_id": "SW-2210", "parent_id": "RTR-8891"}

    def test_basic_upsert_skips_edge_for_root(
        self, equipment_records: list[dict[str, Any]]
    ) -> None:
        client, session = _client_with_mock_session()
        client.upsert_equipment_node_basic(_by_id(equipment_records)["CELL-TWR-1042"])
        assert session.run.call_count == 1


class TestGetDownstreamImpact:
    def test_returns_metrics_for_root_and_downstream(self) -> None:
        client, session = _client_with_mock_session()
        session.run.return_value.single.return_value = {
            "root": {
                "equipment_id": "RTR-8891",
                "equipment_type": "Router",
                "site_name": "Sweetwater-North",
                "cpu_load_pct": 92.0,
                "latency_ms": 340.0,
            },
            "downstream_impact": [
                {"equipment_id": "SW-2210", "equipment_type": "Switch",
                 "packet_loss_pct": 14.5, "temperature_c": 78.0},
                {"equipment_id": None},  # defensive: ignored
            ],
        }

        (context,) = client.get_downstream_impact("RTR-8891")

        cypher = session.run.call_args.args[0]
        for prop in TELEMETRY_PROPERTIES:
            assert f".{prop}" in cypher
        assert context["root_id"] == "RTR-8891"
        assert context["root_type"] == "Router"
        assert context["root_telemetry"]["cpu_load_pct"] == 92.0
        assert context["root_telemetry"]["packet_loss_pct"] is None
        assert set(context["root_telemetry"]) == set(TELEMETRY_PROPERTIES)
        (sw,) = context["downstream_impact"]
        assert sw["equipment_id"] == "SW-2210"
        assert sw["packet_loss_pct"] == 14.5
        assert sw["temperature_c"] == 78.0
        assert sw["signal_strength_dbm"] is None

    def test_unknown_equipment_returns_empty(self) -> None:
        client, session = _client_with_mock_session()
        session.run.return_value.single.return_value = None
        assert client.get_downstream_impact("RTR-0000") == []

    @pytest.mark.parametrize("depth", [1, 3])
    def test_depth_is_inlined_as_integer(self, depth: int) -> None:
        client, session = _client_with_mock_session()
        session.run.return_value.single.return_value = None
        client.get_downstream_impact("RTR-8891", max_depth=depth)
        assert f"[:FEEDS_INTO*1..{depth}]" in session.run.call_args.args[0]
