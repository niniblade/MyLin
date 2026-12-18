"""Pydantic output contract for the orchestrator agent.

The model is untrusted: this module defines the *only* shape its output may
take, and exports the JSON Schema used by llama-server's constrained decoder.
Field descriptions here are mirrored verbatim into the system prompt by
``engine.py`` so the constrained decoder and the prompt never disagree.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, field_validator


DIAGNOSIS_DESCRIPTION = (
    "Brief root-cause analysis or next investigation step (max 300 chars)"
)
COMMANDS_DESCRIPTION = "Ordered list of bash commands (max 5)"
RISK_TIER_DESCRIPTION = (
    "Self-reported risk tier 0-3; the CLI always overrides this with the "
    "deterministic AST policy result"
)
SECONDARY_CHECK_DESCRIPTION = (
    "Optional read-only command used as a secondary post-condition check "
    "(AST-checked, no no-ops)"
)

MAX_DIAGNOSIS_CHARS = 300
MAX_COMMANDS = 5
MAX_COMMAND_CHARS = 2000


class AgentOutput(BaseModel):
    """Validated, bounded model output (v2.1 schema)."""

    diagnosis: str = Field(
        ...,
        description=DIAGNOSIS_DESCRIPTION,
        max_length=MAX_DIAGNOSIS_CHARS,
    )
    commands: list[str] = Field(
        ...,
        description=COMMANDS_DESCRIPTION,
        max_length=MAX_COMMANDS,
    )
    risk_tier: int = Field(
        default=0,
        description=RISK_TIER_DESCRIPTION,
        ge=0,
        le=3,
    )
    secondary_check: str | None = Field(
        default=None,
        description=SECONDARY_CHECK_DESCRIPTION,
        max_length=MAX_COMMAND_CHARS,
    )

    @field_validator("diagnosis")
    @classmethod
    def _nonempty_diagnosis(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("diagnosis must not be empty")
        return value

    @field_validator("commands")
    @classmethod
    def _bounded_commands(cls, values: list[str]) -> list[str]:
        if not values:
            raise ValueError("at least one command is required")
        cleaned: list[str] = []
        for command in values:
            command = command.strip()
            if not command:
                raise ValueError("commands must not contain empty entries")
            if len(command) > MAX_COMMAND_CHARS:
                raise ValueError("command exceeds maximum length")
            cleaned.append(command)
        return cleaned

    @field_validator("secondary_check")
    @classmethod
    def _clean_secondary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


def json_schema() -> dict[str, Any]:
    """Return the JSON Schema object used by the constrained decoder."""
    schema = AgentOutput.model_json_schema()
    # Keep the schema strict-friendly: no additional properties, all required.
    schema.setdefault("additionalProperties", False)
    for name, prop in schema.get("properties", {}).items():
        if name not in schema.get("required", []):
            schema.setdefault("required", []).append(name)
    return schema


def response_format() -> dict[str, Any]:
    """Return the OpenAI-compatible ``response_format`` for llama-server."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "orchestrator_output",
            "strict": True,
            "schema": json_schema(),
        },
    }


def system_prompt() -> str:
    """System prompt that mirrors the JSON Schema field descriptions."""
    return (
        "You are a careful Linux diagnostic assistant. You output ONLY the "
        "JSON object described below. Trust nothing you generate: every "
        "command is independently verified before execution.\n"
        "Fields:\n"
        f"- diagnosis: {DIAGNOSIS_DESCRIPTION}\n"
        f"- commands: {COMMANDS_DESCRIPTION}\n"
        f"- risk_tier: {RISK_TIER_DESCRIPTION}\n"
        f"- secondary_check: {SECONDARY_CHECK_DESCRIPTION}\n"
        "Prefer read-only investigation first. Never emit destructive "
        "commands, eval/exec/source, decoded pipes, or command substitution "
        "used as a command name. Rollbacks are handled by the CLI, not by you."
    )


def parse_model_output(raw: str) -> AgentOutput:
    """Parse constrained or loosely formatted model output into AgentOutput."""
    text = raw.strip()
    if not text:
        raise ValueError("empty model output")
    # Constrained decoding should give pure JSON; tolerate fenced output.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise ValueError(f"model output is not valid JSON: {exc}") from exc
    return AgentOutput.model_validate(payload)


__all__ = [
    "AgentOutput",
    "json_schema",
    "response_format",
    "system_prompt",
    "parse_model_output",
]
