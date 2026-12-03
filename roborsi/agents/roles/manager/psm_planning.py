"""Frozen Planner/Host Engineer/Reviewer orchestration for a managed PSM Episode."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Callable

from roborsi.agents.sessions.psm import ProviderError, ReadAuthorizationExpired, ScopedRole
from roborsi.agents.tools.psm_planning import (
    WORLD, GoalRecipe, PlanningError, PlanningRequest, artifact_ref, check_budget, checked_frontier,
    count, host_reply, identifier, require, role_value, sequence_request,
)
from roborsi.runtime_mode import use_run_mode


_PLANNER = (
    "Decompose the explicit operator request into an ordered selection of the supplied goal kinds. "
    "Use the admitted recipes as given. Reply with a JSON object containing request_id and goals. "
    "Use an empty goals list if the available goals cannot express the request."
)
_REVIEWER = (
    "Review the authorized execution summary. Select one listed recovery option. "
    "Reply with a JSON object containing request_id and action. "
    "The action is advice and does not establish a successful execution or goal."
)
_UNKNOWN_REASONS = {
    "action_outcome_unknown", "physical_unknown", "reconcile_required", "reconciliation_required",
    "infrastructure", "action_grant_unresolved", "uncertain",
}


class _CountedProvider:
    def __init__(self, provider, charge: Callable[[], None]):
        self._provider = provider
        self._charge = charge

    async def chat(self, *args, **kwargs):
        self._charge()
        return await self._provider.chat(*args, **kwargs)


class PsmPlanning:
    """An operator-authorized plan bound to one Host, principal, and Episode.

    The Manager supplies the deployment's admitted recipe catalog and an injected
    CPU Provider. The Host owns every Run, native action, and continuation.
    """

    def __init__(self, host, caller, *, recipes: tuple[GoalRecipe, ...], models: dict,
                 state: Path, provider_factory: Callable, clock: Callable = time.monotonic):
        require(bool(recipes) and all(type(recipe) is GoalRecipe for recipe in recipes), "unsupported_goal")
        self._recipes = {recipe.goal_kind: recipe for recipe in recipes}
        require(len(self._recipes) == len(recipes), "incompatible")
        require(callable(provider_factory) and all(
            role in models and models[role].kind == "mock" for role in ("planner", "reviewer")
        ), "provider_unbound")
        self._host, self._caller = host, caller
        self._world = dict(caller.world)
        self._epoch = caller.authorization_epoch
        self._models = dict(models)
        self._state, self._provider_factory, self._clock = state, provider_factory, clock
        self._lock = threading.RLock()
        self._turn = threading.Lock()
        self._generation = 0
        self._plan_ref = None
        self._scope = None
        self._items = []
        self._ordinal = 0
        self._achieved: set[int] = set()
        self._commands: set[str] = set()
        self._usage = {"agent_calls": 0, "retries": 0, "replans": 0}
        current = self._current("run.submit", "run.read")
        self._deployment = current["deployment_id"]
        self._task_id = current.get("task_id")
        self._initial_revision = current.get("revision", 1)
        require(identifier(self._deployment) and identifier(self._task_id)
                and count(self._initial_revision) and self._initial_revision > 0, "incompatible")
        self._budget = check_budget(current["budget"])
        self._deadline = None

    def _current(self, *operations: str) -> dict:
        current = self._host.current()
        require(type(current) is dict, "unbound")
        require(type(self._epoch) is str and bool(self._epoch)
                and current.get("authorization_epoch") == self._epoch
                and current.get("user_id") == self._caller.user_id
                and all(current.get(name) == value for name, value in self._world.items())
                and set(operations) <= self._caller.capabilities
                and set(operations) <= set(current.get("capabilities", [])), "forbidden")
        return current

    def _live(self, generation: int, expected: dict | None = None) -> None:
        current = self._current("run.submit", "run.read")
        require(current.get("deployment_id") == self._deployment and current.get("task_id") == self._task_id
                and current.get("revision", 1) == self._initial_revision, "stale_identity")
        require(generation == self._generation, "stale_role_output")
        require(self._deadline is not None and self._clock() < self._deadline, "budget_exhausted")
        if expected is not None:
            require(self._snapshot() == expected, "stale_role_output")

    def _snapshot(self) -> dict:
        self._current("run.read")
        try:
            snapshot = host_reply(self._host.managed_status(caller=self._caller.restrict("run.read")))
        except (ValueError, PermissionError) as failure:
            raise PlanningError(getattr(failure, "code", "forbidden")) from None
        checked_frontier(snapshot)
        require(count(snapshot.get("permit_generation")) and type(snapshot.get("state")) is str, "unbound")
        return snapshot

    def _evidence(self, kind: str, ref: dict) -> dict:
        require(artifact_ref(ref), "reconcile_required")
        try:
            receipt = self._host.read_m3_evidence(kind, ref, caller=self._caller.restrict("run.read"))
        except (KeyError, ValueError, PermissionError):
            raise PlanningError("reconcile_required") from None
        require(type(receipt) is dict, "reconcile_required")
        return receipt

    def _role(self, role: str, purpose: str, input_value: dict, generation: int,
              expected: dict | None = None):
        request_id = uuid.uuid4().hex

        def authorized() -> bool:
            try:
                self._live(generation, expected)
            except PlanningError:
                return False
            return True

        def charge() -> None:
            with self._lock:
                self._live(generation, expected)
                require(self._usage["agent_calls"] < self._budget["agent_calls"], "budget_exhausted")
                self._usage["agent_calls"] += 1

        model = self._models[role]
        identity = {
            **self._world, "user_id": self._caller.user_id, "conversation_id": self._caller.conversation_id,
            "role": role, "epoch": self._epoch, "deployment_id": self._deployment,
            "run_id": None if self._scope is None else self._scope["run_id"],
            "task_id": self._task_id,
            "revision": self._initial_revision if self._scope is None else self._scope["revision"],
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        scoped = ScopedRole(
            role, self._state / "m4_roles" / key / "workspace", model, {},
            {"kind": "role_context", "mode": "frozen", "context_id": key,
             "scene_id": self._world["scene_id"], "episode_id": self._world["episode_id"], "role": role},
            mock_provider=lambda name: _CountedProvider(self._provider_factory(name), charge),
            is_authorized=authorized,
        )
        from roborsi.agents.sessions import persistent_agent

        user = json.dumps({"request_id": request_id, "purpose": purpose, **input_value}, ensure_ascii=False)
        try:
            with use_run_mode("frozen"):
                raw = persistent_agent.run_role(
                    role, key, user, system_prompt=_PLANNER if role == "planner" else _REVIEWER,
                    model=model.model, scoped=scoped,
                )
        except ReadAuthorizationExpired:
            self._live(generation, expected)
            raise PlanningError("stale_role_output") from None
        except ProviderError:
            raise PlanningError("provider_failed") from None
        self._live(generation, expected)
        return role_value(raw, request_id, "goals" if role == "planner" else "action")

    def start(self, instruction: str, submission_id: str) -> dict:
        """Decompose an explicit operator request, seal it at the Host, and admit item zero."""
        require(type(instruction) is str and 0 < len(instruction.strip()) <= 4096
                and identifier(submission_id), "incompatible")
        require(self._turn.acquire(blocking=False), "busy")
        try:
            require(self._plan_ref is None, "conflict")
            with self._lock:
                generation = self._generation
                if self._deadline is None:
                    self._deadline = self._clock() + self._budget["wall_ms"] / 1_000
                self._live(generation)
            selection = self._role("planner", "decompose", {
                "instruction": instruction,
                "goals": {name: recipe.original_instruction for name, recipe in self._recipes.items()},
            }, generation)
            with self._lock:
                self._live(generation)
                remaining_ms = int((self._deadline - self._clock()) * 1_000)
                require(remaining_ms > 0, "budget_exhausted")
                request = sequence_request(
                    selection=selection, recipes=self._recipes, budget={**self._budget, "wall_ms": remaining_ms},
                    scope=self._world, deployment_id=self._deployment, submission_id=submission_id,
                )
                reply = host_reply(self._host.submit_sequence(request, caller=self._caller.restrict("run.submit")))
                require(reply.get("submission_id") == submission_id and artifact_ref(reply.get("plan_ref")), "unbound")
                self._plan_ref, self._items = reply["plan_ref"], request["items"]
                seal = self._evidence("PlanSeal", self._plan_ref)
                origin = seal.get("origin", {})
                require(seal.get("submission_id") == submission_id and seal.get("items") == self._items
                        and seal.get("budget") == request["budget"] and origin.get("scope") == self._world
                        and origin.get("deployment_id") == self._deployment, "reconcile_required")
                snapshot = self._snapshot()
                require(snapshot["state"] == "IDLE" and checked_frontier(snapshot) == (0, 0), "unbound")
            return self._reserve(0, 1, snapshot)
        finally:
            self._turn.release()

    def _reserve(self, ordinal: int, revision: int, snapshot: dict) -> dict:
        reply = self._host.reserve_sequence_item(
            self._plan_ref, ordinal, expected_generation=snapshot["permit_generation"],
            expected_F=snapshot["F"], handoff_ref=snapshot.get("handoff_ref"),
            caller=self._caller.restrict("run.submit"),
        )
        return self._remember(reply, ordinal, revision)

    def _remember(self, reply: dict, ordinal: int, revision: int) -> dict:
        reply = host_reply(reply)
        scope = reply.get("scope")
        require(reply.get("kind") == "accepted" and type(scope) is dict and identifier(scope.get("run_id"))
                and all(scope.get(name) == value for name, value in self._world.items())
                and scope.get("task_id") == self._task_id and scope.get("subtask_id") == self._items[ordinal]["subtask_id"]
                and type(scope.get("revision")) is int and scope["revision"] == revision, "unbound")
        with self._lock:
            self._scope, self._ordinal = dict(scope), ordinal
        return reply

    def _run(self, run_id: str) -> dict:
        require(self._scope is not None and self._scope["run_id"] == run_id, "stale_identity")
        return self._scope

    def _check_cut(self, receipt: dict, scope: dict, snapshot: dict, *, scope_key="scope") -> None:
        require(receipt.get(scope_key) == scope and checked_frontier(receipt) == checked_frontier(snapshot),
                "reconcile_required")

    def _at_handoff(self, snapshot: dict, scope: dict) -> tuple[dict, bool]:
        natural = snapshot["state"] == "HANDOFF_READY"
        kind = "GoalAdvanceBoundaryV1" if natural else "PausedGoalSwitchBoundaryV1"
        handoff = self._evidence(kind, snapshot["handoff_ref"])
        if natural:
            facts = self._evidence("BoundaryFactsV1", handoff.get("facts_ref"))
            self._check_cut(facts, scope, snapshot, scope_key="predecessor_scope")
            require(facts.get("plan_ref") == self._plan_ref
                    and artifact_ref(handoff.get("achieved_verdict_ref")), "reconcile_required")
            terminal_ref = facts.get("predecessor_terminal_ref")
        else:
            self._check_cut(handoff, scope, snapshot)
            terminal_ref = handoff.get("terminal_ref")
        terminal = self._evidence("W0RunResult", terminal_ref)
        require(terminal.get("scope") == scope and terminal.get("reconciliation") in {"clear", "pending"}
                and checked_frontier(terminal, "completed_frontier", "consumed_frontier") == checked_frontier(snapshot),
                "reconcile_required")
        return handoff, natural

    def advance(self, run_id: str) -> dict:
        """Advance an authenticated Host handoff by exactly one sealed item."""
        require(self._turn.acquire(blocking=False), "busy")
        try:
            with self._lock:
                self._live(self._generation)
                scope = self._run(run_id)
                snapshot = self._snapshot()
                require(snapshot["state"] in {"HANDOFF_READY", "SWITCH_READY"} and snapshot["run_id"] is None, "not_ready")
                ordinal = self._ordinal + 1
                require(ordinal < len(self._items), "unsupported")
                handoff, natural = self._at_handoff(snapshot, scope)
                revision = scope["revision"] + 1
                require(handoff.get("next_plan_ordinal") == ordinal
                        and handoff.get("next_revision") == revision
                        and (not natural or handoff.get("next_subtask_id") == self._items[ordinal]["subtask_id"]),
                        "reconcile_required")
                if natural:
                    self._achieved.add(self._ordinal)
            return self._reserve(ordinal, revision, snapshot)
        finally:
            self._turn.release()

    def pause(self, run_id: str, command_id: str) -> dict:
        require(identifier(command_id), "incompatible")
        with self._lock:
            self._current("run.stop")
            scope = self._run(run_id)
            snapshot = self._snapshot()
            require(snapshot["run_id"] == scope["run_id"], "not_ready")
            if snapshot["state"] == "ACTIVE":
                self._generation += 1
            return host_reply(self._host.pause_sequence(
                self._plan_ref, command_id, caller=self._caller.restrict("run.stop"),
            ))

    def stop(self, command_id: str) -> dict:
        """Keep the control path available while a Provider turn is blocked."""
        require(identifier(command_id), "incompatible")
        with self._lock:
            self._current("run.stop")
            self._generation += 1
            if self._plan_ref is None:
                return {"state": "cancelled", "command_id": command_id}
            return host_reply(self._host.stop_sequence(
                self._plan_ref, command_id, caller=self._caller.restrict("run.stop"),
            ))

    def _read_run(self, run_id: str, operation: str) -> dict:
        scope = self._run(run_id)
        self._current("run.read")
        target = {k: scope[k] for k in ("environment_id", "episode_id", "run_id")}
        record = host_reply(self._host.run_control(
            {"kind": "control", "operation": operation, "target": target},
            self._caller.restrict("run.read"),
        ))
        require(record.get("scope") == scope, "stale_identity")
        return record

    def _recovery_options(self, scope: dict, snapshot: dict, pause_id: str | None) -> tuple[list[str], dict]:
        if pause_id is not None:
            require(identifier(pause_id) and snapshot["state"] == "PAUSED"
                    and snapshot["run_id"] == scope["run_id"], "reconcile_required")
            pause = host_reply(self._host.pause_sequence(
                self._plan_ref, pause_id, caller=self._caller.restrict("run.stop"),
            ))
            require(pause.get("state") == "PAUSED" and pause.get("pause_id") == pause_id
                    and pause.get("run_id") == scope["run_id"], "reconcile_required")
            proof = self._evidence("PauseReceipt", pause.get("receipt"))
            self._check_cut(proof, scope, snapshot)
            require(proof.get("pause_id") == pause_id
                    and proof.get("ticket_disposition") in {"acknowledged", "none", "aborted"}, "reconcile_required")
            options = []
            if (count(proof.get("stop_frontier")) and proof["stop_frontier"] > snapshot["F"]
                    and proof["ticket_disposition"] == "acknowledged"):
                options.append("resume")
            if self._usage["replans"] < self._budget["replans"]:
                options.append("replan")
                if self._ordinal + 1 < len(self._items):
                    options.append("switch_goal")
            return options, {"receipt": pause["receipt"], "execution": "paused"}

        require(snapshot["state"] == "PARKED" and snapshot["run_id"] is None, "reconcile_required")
        facts = self._evidence("BoundaryFactsV1", snapshot.get("stopped_facts_ref"))
        self._check_cut(facts, scope, snapshot, scope_key="predecessor_scope")
        terminal = self._evidence("W0RunResult", facts.get("predecessor_terminal_ref"))
        stop = self._evidence("StopReceipt", snapshot.get("stop_receipt_ref"))
        require(facts.get("plan_ref") == stop.get("plan_ref") == self._plan_ref
                and stop.get("original_run_id_or_null") == scope["run_id"]
                and terminal.get("scope") == scope and terminal.get("execution") == "stopped"
                and terminal.get("reason") == "ordinary_stop" and terminal.get("reconciliation") in {"clear", "pending"}
                and checked_frontier(terminal, "completed_frontier", "consumed_frontier") == checked_frontier(snapshot),
                "reconcile_required")
        return (["retry"] if self._usage["retries"] < self._budget["transport_retries"] else [],
                {"receipt": facts["predecessor_terminal_ref"], "execution": "stopped"})

    def recover(self, run_id: str, command_id: str, *, pause_id: str | None = None) -> dict:
        """Authorize one recovery decision from the current typed Host cut."""
        require(identifier(command_id) and command_id != pause_id, "incompatible")
        require(self._turn.acquire(blocking=False), "busy")
        try:
            with self._lock:
                generation = self._generation
                self._live(generation)
                require(command_id not in self._commands, "conflict")
                scope = self._run(run_id)
                snapshot = self._snapshot()
                if snapshot["run_id"] == run_id:
                    status = self._read_run(run_id, "status")
                    if status.get("reconciliation") == "required":
                        self.stop(command_id)
                        raise PlanningError("reconcile_required")
                options, summary = self._recovery_options(scope, snapshot, pause_id)
                require(options, "budget_exhausted")
            action = self._role("reviewer", "recover", {
                "execution": summary["execution"], "F": snapshot["F"], "L": snapshot["L"],
                "goal": self._items[self._ordinal]["goal_kind"], "options": [*options, "stop"],
            }, generation, snapshot)
            require(type(action) is str and action in {*options, "stop"}, "unsupported_recovery")
            with self._lock:
                self._live(generation, snapshot)
                self._commands.add(command_id)
                if action == "stop":
                    return self.stop(command_id)
                caller = self._caller.restrict("run.submit")
                if action == "retry":
                    self._usage["retries"] += 1
                    reply = self._host.continue_stopped_item(
                        self._plan_ref, command_id, caller=caller, stopped_facts_ref=snapshot["stopped_facts_ref"],
                        stop_receipt_ref=snapshot["stop_receipt_ref"],
                    )
                    return self._remember(reply, self._ordinal, scope["revision"])
                if action == "resume":
                    return host_reply(self._host.resume_sequence(self._plan_ref, pause_id, command_id, caller=caller))
                self._usage["replans"] += 1
                if action == "replan":
                    return host_reply(self._host.replan_sequence(self._plan_ref, pause_id, command_id, caller=caller))
                return host_reply(self._host.switch_sequence_goal(
                    self._plan_ref, pause_id, command_id, caller=caller, target_ordinal=self._ordinal + 1,
                ))
        finally:
            self._turn.release()

    def status(self, run_id: str) -> dict:
        return self._read_run(run_id, "status")

    def result(self, run_id: str) -> dict:
        """Project execution, subgoal and overall verdict independently."""
        with self._lock:
            status = self._read_run(run_id, "result")
            F, L = checked_frontier(status, "completed_frontier", "consumed_frontier")
            task = status.get("task") if type(status.get("task")) is dict else {}
            execution = status.get("execution", status.get("state", "unknown"))
            reason = status.get("reason")
            unknown = status.get("reconciliation") == "required" or reason in _UNKNOWN_REASONS
            subgoal = "unverified"
            overall = "unverified"
            if not unknown and status.get("kind") == "run_result" and execution == "completed":
                predicate = status.get("subgoal") or {}
                if predicate.get("authority") != "none" and predicate.get("evidence"):
                    subgoal = predicate.get("value", "unverified")
                official = task.get("authority") == "environment" and bool(task.get("evidence"))
                if reason == "official_horizon" and official and task.get("value") == "not_achieved":
                    overall = "not_achieved"
                if (reason == "official_latch" and official and task.get("value") == "achieved"
                        and self._ordinal == len(self._items) - 1
                        and self._achieved == set(range(self._ordinal))):
                    overall = "achieved"
            return {
                "schema": "psm_m4_outcome_v1", "scope": dict(status["scope"]),
                "execution": execution, "reason": reason, "subgoal": subgoal, "task": overall,
                "F": F, "L": L, "reconciliation": status.get("reconciliation"),
                "usage": {**self._usage, "action_steps": F},
            }


def mount_psm_planning(app, session_for: Callable[[str], PsmPlanning], *, dependencies: list) -> None:
    """Install the opt-in operator route with the Bridge's authorization and worker pools.

    The Manager owns session_for and must resolve an already admitted caller.
    The existing QA pool can wait on Provider turns. Host control uses the
    independent Bridge control pool.
    """
    from fastapi import HTTPException
    from fastapi.concurrency import run_in_threadpool

    require(dependencies and callable(session_for), "forbidden")

    @app.post("/planning", dependencies=dependencies)
    async def planning(body: PlanningRequest) -> dict:
        try:
            controller = await run_in_threadpool(session_for, body.session)
            require(isinstance(controller, PsmPlanning), "forbidden")
            arguments = body.model_dump(exclude={"operation", "session"}, exclude_none=True)
            invoke = partial(getattr(controller, body.operation), **arguments)
            if body.operation in {"start", "recover"}:
                reply = await asyncio.get_running_loop().run_in_executor(app.state.qa_workers, invoke)
            else:
                reply = await run_in_threadpool(invoke)
            controller._current("run.stop" if body.operation in {"pause", "stop"} else "run.read")
            return reply
        except PlanningError as failure:
            http_status = 403 if failure.code == "forbidden" else 409
            raise HTTPException(status_code=http_status, detail=failure.code) from None
