"""
neo4j_client.py
---------------
Thin, typed wrapper around the Neo4j Python driver.

Responsibilities:
    * Own the driver lifecycle (single shared driver, verified connectivity).
    * Expose small, purpose-built query methods rather than a generic
      "run any cypher" method, so callers can't accidentally leak raw
      Cypher construction (and injection risk) into business logic.
    * Centralize error handling / logging for all graph access.
"""

from __future__ import annotations

import logging
from typing import Any, Self

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

from src.config import settings

logger = logging.getLogger(__name__)

# Per-metric telemetry properties stored on every Equipment node. Each holds
# the latest known value of that metric (property names encode the unit).
TELEMETRY_PROPERTIES: tuple[str, ...] = (
    "packet_loss_pct",
    "cpu_load_pct",
    "latency_ms",
    "signal_strength_dbm",
    "temperature_c",
)

# Properties written by older versions of the ETL (single "latest metric"
# snapshot). Removed on upsert so re-running the ETL migrates old nodes.
_LEGACY_PROPERTIES: tuple[str, ...] = (
    "last_metric_name",
    "last_metric_value",
    "last_metric_unit",
)

# Cypher map-projection fragment, built from the constant tuple above (never
# from user input), e.g. ".equipment_id, .equipment_type, .packet_loss_pct".
_NODE_PROJECTION = ", ".join(
    f".{prop}" for prop in ("equipment_id", "equipment_type", *TELEMETRY_PROPERTIES)
)
_LEGACY_REMOVE = ", ".join(f"n.{prop}" for prop in _LEGACY_PROPERTIES)

_NODE_UPSERT_CYPHER = f"""
MERGE (n:Equipment {{equipment_id: $equipment_id}})
SET n.equipment_type = $equipment_type,
    n.site_name = $site_name,
    n.last_raw_log = $last_raw_log,
    n.last_seen = $last_seen,
    n += $metrics
REMOVE {_LEGACY_REMOVE}
"""


def _node_params(record: dict[str, Any]) -> dict[str, Any]:
    """
    Build Cypher parameters for an equipment upsert. Only known telemetry
    properties are passed through, so arbitrary keys can never be written
    onto the node via the `n += $metrics` map merge.
    """
    metrics = {
        prop: float(value)
        for prop, value in (record.get("metrics") or {}).items()
        if prop in TELEMETRY_PROPERTIES and value is not None
    }
    return {
        "equipment_id": record["equipment_id"],
        "equipment_type": record["equipment_type"],
        "site_name": record["site_name"],
        "last_raw_log": record.get("last_raw_log", ""),
        "last_seen": record.get("last_seen", ""),
        "metrics": metrics,
    }


class Neo4jClient:
    """Manages a Neo4j driver instance and exposes domain-specific queries."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> None:
        self._uri = uri or settings.neo4j_uri
        self._user = user or settings.neo4j_user
        self._password = password or settings.neo4j_password
        self._driver: Driver | None = None

    def connect(self) -> None:
        """Lazily initialize and verify the driver connection."""
        if self._driver is not None:
            return
        try:
            self._driver = GraphDatabase.driver(
                self._uri, auth=(self._user, self._password)
            )
            self._driver.verify_connectivity()
            logger.info("Connected to Neo4j at %s", self._uri)
        except ServiceUnavailable as exc:
            logger.error("Neo4j is unreachable at %s: %s", self._uri, exc)
            raise

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema / write operations (used by the ETL pipeline)
    # ------------------------------------------------------------------

    def ensure_constraints(self) -> None:
        """Create uniqueness constraints so MERGE calls stay idempotent."""
        self.connect()
        assert self._driver is not None
        statements = [
            (
                "CREATE CONSTRAINT equipment_id_unique IF NOT EXISTS "
                "FOR (n:Equipment) REQUIRE n.equipment_id IS UNIQUE"
            ),
        ]
        with self._driver.session() as session:
            for stmt in statements:
                session.run(stmt)
        logger.info("Neo4j constraints ensured.")

    def upsert_equipment_node(self, record: dict[str, Any]) -> None:
        """
        Upsert a single equipment node (CellTower / Router / Switch) and,
        if a parent_id is present, connect it with a FEEDS_INTO relationship
        representing downstream network dependency.

        `record` keys: equipment_id, equipment_type, site_name, parent_id,
        last_raw_log, last_seen, and `metrics` (a dict of
        TELEMETRY_PROPERTIES -> latest value). MERGE keeps this idempotent.
        """
        self.connect()
        assert self._driver is not None

        cypher = _NODE_UPSERT_CYPHER + """
        WITH n
        CALL apoc.do.when(
            $parent_id IS NOT NULL AND $parent_id <> '',
            'MERGE (p:Equipment {equipment_id: $parent_id}) '
            + 'MERGE (p)-[:FEEDS_INTO]->(n) RETURN p',
            'RETURN null AS p',
            {parent_id: $parent_id, n: n}
        ) YIELD value
        RETURN n
        """
        # NOTE: apoc.do.when requires the APOC plugin. For environments
        # without APOC, use the fallback method `upsert_equipment_node_basic`.
        params = {**_node_params(record), "parent_id": record.get("parent_id") or None}
        try:
            with self._driver.session() as session:
                session.run(cypher, params)
        except Neo4jError as exc:
            logger.warning(
                "APOC-based upsert failed (%s); falling back to basic upsert.",
                exc,
            )
            self.upsert_equipment_node_basic(record)

    def upsert_equipment_node_basic(self, record: dict[str, Any]) -> None:
        """
        APOC-free upsert: one MERGE for the node (with all latest telemetry
        properties) and, if parent_id is set, one MERGE for the FEEDS_INTO
        edge. Accepts the same `record` shape as `upsert_equipment_node`.
        """
        self.connect()
        assert self._driver is not None

        edge_cypher = """
        MATCH (n:Equipment {equipment_id: $equipment_id})
        MERGE (p:Equipment {equipment_id: $parent_id})
        MERGE (p)-[:FEEDS_INTO]->(n)
        """
        params = _node_params(record)
        with self._driver.session() as session:
            session.run(_NODE_UPSERT_CYPHER, params)
            if record.get("parent_id"):
                session.run(
                    edge_cypher,
                    {"equipment_id": params["equipment_id"], "parent_id": record["parent_id"]},
                )

    # ------------------------------------------------------------------
    # Read operations (used by the LangGraph agent)
    # ------------------------------------------------------------------

    def get_downstream_impact(
        self, equipment_id: str, max_depth: int = 3
    ) -> list[dict[str, Any]]:
        """
        Given an equipment_id, return all downstream components that would
        be impacted if this node fails, walking FEEDS_INTO relationships
        up to `max_depth` hops.

        Returns a single-element list (or [] if the equipment is unknown):
            {
                "root_id", "root_type", "site_name",
                "root_telemetry": {<TELEMETRY_PROPERTIES>: value | None},
                "downstream_impact": [
                    {"equipment_id", "equipment_type", <TELEMETRY_PROPERTIES>...},
                ],
            }
        Missing metrics come back as None.
        """
        self.connect()
        assert self._driver is not None

        depth = int(max_depth)
        cypher = f"""
        MATCH (root:Equipment {{equipment_id: $equipment_id}})
        OPTIONAL MATCH (root)-[:FEEDS_INTO*1..{depth}]->(downstream:Equipment)
        WITH root, collect(DISTINCT downstream) AS downstream_nodes
        RETURN root {{ {_NODE_PROJECTION}, .site_name }} AS root,
               [d IN downstream_nodes | d {{ {_NODE_PROJECTION} }}] AS downstream_impact
        """
        with self._driver.session() as session:
            result = session.run(cypher, {"equipment_id": equipment_id})
            record = result.single()
            if record is None:
                return []
            return [self._format_impact_record(record["root"], record["downstream_impact"])]

    @staticmethod
    def _format_impact_record(
        root: dict[str, Any], downstream_nodes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Shape raw Cypher projections into the graph_context dict used by the agent."""
        downstream = [
            {
                "equipment_id": node.get("equipment_id"),
                "equipment_type": node.get("equipment_type"),
                **{prop: node.get(prop) for prop in TELEMETRY_PROPERTIES},
            }
            for node in downstream_nodes
            if node and node.get("equipment_id")
        ]
        return {
            "root_id": root.get("equipment_id"),
            "root_type": root.get("equipment_type"),
            "site_name": root.get("site_name"),
            "root_telemetry": {prop: root.get(prop) for prop in TELEMETRY_PROPERTIES},
            "downstream_impact": downstream,
        }


# Module-level singleton reused across the FastAPI app / agent graph.
neo4j_client = Neo4jClient()
