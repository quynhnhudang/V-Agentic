"""
schemas.py
----------
Pydantic models shared by the agent graph and the API gateway.

`NextBestAction` is both the LLM's structured-output schema (passed to
`with_structured_output`) and the core of the HTTP response, so the shape
the model is constrained to is exactly the shape the API returns.

Strict structured-output modes (OpenAI / Groq `json_schema` with
`strict: true`) require every property to be required and disallow
defaults, so fields here deliberately have no default values.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class NextBestAction(BaseModel):
    """A structured Next-Best-Action recommendation for a field technician."""

    summary: str = Field(
        description="One or two plain-English sentences summarizing the issue.",
    )
    resolution_steps: list[str] = Field(
        description="Ordered, concrete, actionable steps for the technician.",
    )
    safety_warnings: list[str] = Field(
        description="Relevant safety warnings; an empty list if none apply.",
    )
    severity: str = Field(
        description="The severity label exactly as provided, e.g. 'P2-High'.",
    )
    requires_human_escalation: bool = Field(
        description=(
            "True only if the issue cannot be safely resolved by the field "
            "technician alone (e.g. suspected fiber cut, physical damage, or "
            "a safety hazard); otherwise false."
        ),
    )
