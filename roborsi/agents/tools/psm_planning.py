"""Validate PSM role output and compile it into the existing Host sequence ABI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


WORLD = ("environment_id", "scene_id", "episode_id")
BUDGET_FIELDS = ("action_steps", "replans", "wall_ms", "transport_retries", "agent_calls")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_REF = re.compile(r"[0-9a-f]{64}\Z")


class PlanningError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def require(condition, code: str) -> None:
    if not condition:
        raise PlanningError(code)


def identifier(value) -> bool:
    return type(value) is str and _NAME.fullmatch(value) is not None


def count(value) -> bool:
    return type(value) is int and value >= 0


def artifact_ref(value) -> bool:
    return (type(value) is dict and set(value) == {"artifact_id", "sha256"}
            and type(value["artifact_id"]) is str and bool(value["artifact_id"])
            and type(value["sha256"]) is str and _REF.fullmatch(value["sha256"]) is not None)


def host_reply(value: dict) -> dict:
    require(type(value) is dict, "unbound")
    if value.get("kind") == "error":
        code = value.get("code")
        raise PlanningError(code if identifier(code) else "unbound")
    return value


@dataclass(frozen=True)
class GoalRecipe:
    """An admitted deployment recipe selected from a trusted capability catalog."""

    goal_kind: str
    original_instruction: str
    predicate_id: str
    predicate_version: str

    def __post_init__(self):
        require(identifier(self.goal_kind) and all(
            type(value) is str and bool(value.strip())
            for value in (self.original_instruction, self.predicate_id, self.predicate_version)
        ), "incompatible")

    def item(self, ordinal: int, budget: dict) -> dict:
        return {
            "subtask_id": f"m4-{ordinal}",
            "goal_kind": self.goal_kind,
            "original_instruction": self.original_instruction,
            "predicate_id": self.predicate_id,
            "predicate_version": self.predicate_version,
            "entity_hints": [],
            "budget": dict(budget),
        }


def check_budget(value: dict) -> dict:
    require(type(value) is dict and all(count(value.get(name)) for name in BUDGET_FIELDS)
            and value["action_steps"] > 0 and value["wall_ms"] > 0, "incompatible")
    return {name: value[name] for name in BUDGET_FIELDS}


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, "invalid_role_output")
        result[name] = value
    return result


def role_value(raw: str, request_id: str, field: str):
    require(type(raw) is str and len(raw) <= 8_000, "invalid_role_output")
    try:
        reply = json.loads(raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        raise PlanningError("invalid_role_output") from None
    require(type(reply) is dict and set(reply) == {"request_id", field}, "invalid_role_output")
    require(reply["request_id"] == request_id, "stale_role_output")
    return reply[field]


def sequence_request(*, selection: list, recipes: dict[str, GoalRecipe], budget: dict,
                     scope: dict, deployment_id: str, submission_id: str) -> dict:
    require(type(selection) is list and 0 < len(selection) <= 32, "invalid_role_output")
    require(all(type(kind) is str and kind in recipes for kind in selection), "unsupported_goal")
    require(identifier(submission_id) and identifier(deployment_id), "incompatible")
    require(set(scope) == set(WORLD) and all(identifier(value) for value in scope.values()), "unbound")
    return {
        "submission_id": submission_id, "scope": dict(scope), "deployment_id": deployment_id,
        "budget": dict(budget),
        "items": [recipes[kind].item(ordinal, budget) for ordinal, kind in enumerate(selection)],
    }


def checked_frontier(record: dict, completed="F", consumed="L") -> tuple[int, int]:
    F, L = record.get(completed), record.get(consumed)
    require(count(F) and count(L) and L <= F, "reconcile_required")
    return F, L


_REQUEST_FIELDS = {
    "start": {"instruction", "submission_id"},
    "status": {"run_id"}, "result": {"run_id"}, "advance": {"run_id"},
    "pause": {"run_id", "command_id"}, "recover": {"run_id", "command_id"},
    "stop": {"command_id"},
}


class PlanningRequest(BaseModel):
    """Operator-only Bridge input. Scope, budget, and proof are resolved at the Host."""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation: Literal["start", "status", "result", "advance", "pause", "recover", "stop"]
    session: str = "direct"
    instruction: str | None = None
    submission_id: str | None = None
    run_id: str | None = None
    command_id: str | None = None
    pause_id: str | None = None

    @model_validator(mode="after")
    def authorize_shape(self):
        supplied = self.model_fields_set - {"operation", "session"}
        fields = _REQUEST_FIELDS[self.operation]
        valid = supplied == fields or (self.operation == "recover" and supplied == fields | {"pause_id"})
        if not valid or not identifier(self.session):
            raise ValueError("invalid managed planning request")
        if "instruction" in supplied and (not self.instruction or len(self.instruction) > 4096):
            raise ValueError("provide an explicit execution instruction")
        if any(not identifier(getattr(self, name)) for name in supplied - {"instruction"}):
            raise ValueError("invalid managed planning identifier")
        return self
