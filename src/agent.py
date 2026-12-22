"""
agent.py
--------
Multi-Agent Engine for FieldOps-Agentic Engine, built with LangGraph.

Graph shape:

    START -> extract_entities -> router --(escalate)--> escalation_node -> END
                                        \\
                                         --(auto_resolve)--> graph_retrieval
                                                                  |
                                                                  v
                                                          severity_classification
                                                                  |
                                                                  v
                                                              action_node -> END

Each node reads/writes a shared, typed `FieldOpsState` TypedDict. Nodes
are pure functions of state -> partial state update, which keeps them
independently unit-testable.
"""

from __future__ import annotations

import json
import logging
import math
import re
import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from src.config import settings
from src.graph_db.neo4j_client import Neo4jClient, neo4j_client
from src.models.severity_model import (
    SeverityPredictor,
    TelemetryFeatures,
    severity_predictor,
)
from src.schemas import NextBestAction

logger = logging.getLogger(__name__)

# langchain-openai 0.2.x warns on every structured-output call that passes a
# Pydantic schema ("Streaming ... not yet supported") and then correctly
# makes a normal, non-streaming request. We never stream that call, so the
# warning is pure log noise.
warnings.filterwarnings(
    "ignore",
    message="Streaming with Pydantic response_format not yet supported",
    category=UserWarning,
)

_EQUIPMENT_ID_PATTERN = re.compile(
    r"\b(?:CELL-TWR|RTR|SW)-\d{3,5}\b", flags=re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

class FieldOpsState(TypedDict, total=False):
    """Shared state threaded through every node in the graph."""

    user_query: str                      # Raw transcribed technician query
    equipment_id: str | None             # Extracted equipment identifier
    route: Literal["escalate", "auto_resolve"]
    graph_context: dict[str, Any]        # Neo4j downstream-impact result
    telemetry_features: dict[str, float]  # Feature vector fed to the severity model
    severity_label: str                  # e.g. "P1-Critical"
    severity_confidence: float
    final_decision: dict[str, Any]       # Structured Next-Best-Action payload
    error: str | None                    # Populated if a node hits a recoverable error


# ---------------------------------------------------------------------------
# LLM client (shared across nodes that need one)
# ---------------------------------------------------------------------------

def _build_llm(temperature: float = 0.0) -> ChatOpenAI:
    """
    Build a chat model for the configured provider (LLM_PROVIDER). Groq,
    OpenAI and Ollama all expose OpenAI-compatible APIs, so a single
    ChatOpenAI client works for each; only the base URL differs.
    """
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.resolved_llm_base_url,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Node: Entity Extraction
# ---------------------------------------------------------------------------

def extract_entities_node(state: FieldOpsState) -> dict[str, Any]:
    """
    Extract the equipment_id from the free-text technician query.
    Tries a fast regex match first (cheap, deterministic); falls back to an
    LLM call only if regex finds nothing, to minimize latency/cost.
    """
    query = state["user_query"]
    match = _EQUIPMENT_ID_PATTERN.search(query)
    if match:
        equipment_id = match.group(0).upper()
        logger.info("Extracted equipment_id via regex: %s", equipment_id)
        return {"equipment_id": equipment_id}

    logger.info("No equipment_id match via regex; falling back to LLM extraction.")
    llm = _build_llm()
    prompt = (
        "Extract the network equipment identifier (e.g. CELL-TWR-1042, "
        "RTR-8891, SW-2210) mentioned in the technician's message below. "
        "Respond with ONLY the identifier, or the literal string NONE if "
        f"no identifier is present.\n\nMessage: {query}"
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        candidate = response.content.strip().upper()
        equipment_id = None if candidate == "NONE" else candidate
    except Exception as exc:
        logger.exception("LLM entity extraction failed; proceeding without equipment_id.")
        return {"equipment_id": None, "error": f"Entity extraction failed: {exc}"}

    return {"equipment_id": equipment_id}


# ---------------------------------------------------------------------------
# Node: Router
# ---------------------------------------------------------------------------

_ESCALATION_KEYWORDS = (
    "explosion", "fire", "injury", "injured", "electrocut", "gas leak",
    "downed line", "live wire", "emergency", "life safety",
)


def router_node(state: FieldOpsState) -> dict[str, Any]:
    """
    Decide whether the query requires immediate human/manager escalation
    (e.g. safety-critical incidents) or can proceed through automated
    graph + ML resolution.
    """
    query_lower = state["user_query"].lower()

    if any(keyword in query_lower for keyword in _ESCALATION_KEYWORDS):
        logger.warning("Escalation keyword detected; routing to manager escalation.")
        return {"route": "escalate"}

    if not state.get("equipment_id"):
        logger.info("No equipment_id resolved; routing to manager escalation.")
        return {"route": "escalate"}

    return {"route": "auto_resolve"}


def route_decision(state: FieldOpsState) -> Literal["escalate", "auto_resolve"]:
    """Conditional-edge selector function (reads pre-computed route)."""
    return state.get("route", "escalate")


# ---------------------------------------------------------------------------
# Node: Manager Escalation (terminal, for the "escalate" branch)
# ---------------------------------------------------------------------------

def escalation_node(state: FieldOpsState) -> dict[str, Any]:
    """Produce a final decision payload directing the technician to escalate."""
    decision = {
        "summary": (
            "This request requires manager/NOC escalation rather than "
            "automated resolution (safety-relevant language detected or "
            "equipment could not be identified)."
        ),
        "resolution_steps": [
            "Do not attempt further remote remediation.",
            "Contact the Network Operations Center (NOC) on the emergency line.",
            (
                "Provide your location, equipment ID (if known), and a description "
                "of the observed conditions."
            ),
        ],
        "safety_warnings": [
            (
                "If there is any risk to personal safety (fire, live electrical, "
                "structural damage), evacuate the area immediately and call 911."
            ),
        ],
        "severity": "P1-Critical" if state.get("route") == "escalate" else "Unknown",
        "requires_human_escalation": True,
    }
    return {"final_decision": decision}


# ---------------------------------------------------------------------------
# Node: Graph Retrieval (Neo4j)
# ---------------------------------------------------------------------------

def graph_retrieval_node(
    state: FieldOpsState, client: Neo4jClient | None = None
) -> dict[str, Any]:
    """
    Query Neo4j for the downstream network topology impacted by the
    identified equipment_id.
    """
    client = client or neo4j_client
    equipment_id = state.get("equipment_id")
    if not equipment_id:
        return {"graph_context": {}, "error": "No equipment_id available for graph lookup."}

    try:
        results = client.get_downstream_impact(equipment_id)
        graph_context = results[0] if results else {}
        if not graph_context:
            logger.warning("No graph context found for equipment_id=%s", equipment_id)
        return {"graph_context": graph_context}
    except Exception as exc:
        logger.exception("Neo4j graph retrieval failed for %s", equipment_id)
        return {"graph_context": {}, "error": f"Graph retrieval failed: {exc}"}


# ---------------------------------------------------------------------------
# Node: Severity Classification (PyTorch)
# ---------------------------------------------------------------------------

def _numeric_values(values: Iterable[Any]) -> list[float]:
    """Keep only finite numeric values (drops None, NaN, bools, strings)."""
    numbers: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value):
            numbers.append(float(value))
    return numbers


def build_telemetry_features(graph_context: dict[str, Any]) -> TelemetryFeatures:
    """
    Derive the severity model's feature vector from the graph context.

    Combines the root equipment's own latest telemetry with the worst case
    across its downstream nodes: max packet loss, latency, CPU load and
    temperature, and min (weakest) signal strength. Any metric with no
    reading anywhere falls back to the `TelemetryFeatures` default.
    """
    root = graph_context.get("root_telemetry") or {}
    nodes = [root, *(graph_context.get("downstream_impact") or [])]
    defaults = TelemetryFeatures()

    def observed(prop: str) -> list[float]:
        return _numeric_values(node.get(prop) for node in nodes)

    return TelemetryFeatures(
        signal_strength_dbm=min(observed("signal_strength_dbm"), default=defaults.signal_strength_dbm),
        packet_loss_pct=max(observed("packet_loss_pct"), default=defaults.packet_loss_pct),
        latency_ms=max(observed("latency_ms"), default=defaults.latency_ms),
        cpu_load_pct=max(observed("cpu_load_pct"), default=defaults.cpu_load_pct),
        temperature_celsius=max(observed("temperature_c"), default=defaults.temperature_celsius),
    )


def severity_classification_node(
    state: FieldOpsState, predictor: SeverityPredictor | None = None
) -> dict[str, Any]:
    """
    Build a feature vector from the root equipment's telemetry plus the
    worst-case downstream telemetry, and run it through the PyTorch
    severity classifier.
    """
    predictor = predictor or severity_predictor
    features = build_telemetry_features(state.get("graph_context") or {})
    logger.info("Severity features: %s", features)

    label, confidence = predictor.predict(features)
    return {
        "telemetry_features": asdict(features),
        "severity_label": label.value,
        "severity_confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Node: Action Node (LLM -> structured JSON Next-Best-Action)
# ---------------------------------------------------------------------------

_ACTION_SYSTEM_PROMPT = """You are a senior telecom field-operations assistant.
Given a technician's query, the affected equipment's telemetry and downstream \
network topology, and an ML-derived severity classification, return a \
Next-Best-Action as a JSON object with these fields:
  - "summary": a one or two sentence plain-English summary of the issue
  - "resolution_steps": an ordered list of concrete, actionable steps
  - "safety_warnings": a list of relevant safety warnings (can be empty)
  - "severity": the severity label exactly as given
  - "requires_human_escalation": true only if the technician cannot safely \
resolve the issue alone (e.g. suspected fiber cut, physical damage, or a \
safety hazard); otherwise false
Ground every step in the telemetry provided and never invent readings."""


def _fallback_decision(state: FieldOpsState) -> dict[str, Any]:
    """Safe payload returned when the LLM call or its validation fails."""
    return NextBestAction(
        summary="Automated action generation failed; manual review required.",
        resolution_steps=["Escalate to NOC for manual assessment."],
        safety_warnings=[],
        severity=state.get("severity_label", "Unknown"),
        requires_human_escalation=True,
    ).model_dump()


def action_node(state: FieldOpsState) -> dict[str, Any]:
    """
    Generate the final Next-Best-Action via LLM structured output.

    `with_structured_output(NextBestAction)` makes the provider return
    schema-conformant JSON (strict `json_schema` by default; see
    LLM_STRUCTURED_OUTPUT_METHOD), which LangChain parses straight into the
    Pydantic model, so no manual JSON parsing is needed. The severity is
    always taken from the classifier, never from the LLM. The model may
    raise `requires_human_escalation` but its other output is advisory.
    Any failure yields a safe fallback flagged with `error` (never cached).
    """
    user_content = json.dumps(
        {
            "technician_query": state["user_query"],
            "equipment_id": state.get("equipment_id"),
            "graph_context": state.get("graph_context", {}),
            "telemetry_features": state.get("telemetry_features", {}),
            "severity_label": state.get("severity_label", "Unknown"),
            "severity_confidence": state.get("severity_confidence", 0.0),
        }
    )
    messages = [
        SystemMessage(content=_ACTION_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    try:
        structured_llm = _build_llm(temperature=0.2).with_structured_output(
            NextBestAction, method=settings.llm_structured_output_method
        )
        result = structured_llm.invoke(messages)
        # json_schema / json_mode / function_calling all return the model
        # instance; validate anyway (function_calling yields None if the
        # model skips the tool call).
        action = (
            result if isinstance(result, NextBestAction) else NextBestAction.model_validate(result)
        )
    except Exception as exc:
        logger.exception("Action node structured-output call failed.")
        # Flag the fallback so the gateway never caches it.
        return {
            "final_decision": _fallback_decision(state),
            "error": f"Action generation failed: {exc}",
        }

    decision = action.model_dump()
    decision["severity"] = state.get("severity_label") or action.severity
    return {"final_decision": decision}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_agent_graph():
    """Compile and return the LangGraph StateGraph for the FieldOps engine."""
    graph = StateGraph(FieldOpsState)

    graph.add_node("extract_entities", extract_entities_node)
    graph.add_node("router", router_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("graph_retrieval", graph_retrieval_node)
    graph.add_node("severity_classification", severity_classification_node)
    graph.add_node("action", action_node)

    graph.set_entry_point("extract_entities")
    graph.add_edge("extract_entities", "router")

    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "escalate": "escalation",
            "auto_resolve": "graph_retrieval",
        },
    )

    graph.add_edge("escalation", END)
    graph.add_edge("graph_retrieval", "severity_classification")
    graph.add_edge("severity_classification", "action")
    graph.add_edge("action", END)

    return graph.compile()


# Module-level compiled graph, reused by the FastAPI gateway.
fieldops_agent = build_agent_graph()


@dataclass(frozen=True)
class AgentResult:
    """Outcome of one agent run: the decision plus any recoverable error."""

    decision: dict[str, Any]
    error: str | None = None

    @property
    def cacheable(self) -> bool:
        """Only clean runs may be cached; degraded/fallback payloads may not."""
        return self.error is None


_NO_DECISION: dict[str, Any] = {
    "summary": "No decision was generated.",
    "resolution_steps": [],
    "safety_warnings": [],
    "severity": "Unknown",
    "requires_human_escalation": True,
}


def run_agent(user_query: str) -> AgentResult:
    """
    Convenience entrypoint: run the full graph for a single query.

    Synchronous and blocking (LLM + Neo4j I/O); async callers should run it
    in a worker thread (see `src.main.dispatch`).
    """
    initial_state: FieldOpsState = {"user_query": user_query}
    final_state = fieldops_agent.invoke(initial_state)
    decision = final_state.get("final_decision")
    if not decision:
        return AgentResult(decision=dict(_NO_DECISION), error="No decision was generated.")
    return AgentResult(decision=decision, error=final_state.get("error"))
