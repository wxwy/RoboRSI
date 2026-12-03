"""Focused M4 contract regressions with an injected scoped role Provider."""

from dataclasses import replace
import json
from types import SimpleNamespace
from threading import Event, Thread

import pytest

from roborsi.agents.roles.manager.psm_planning import PsmPlanning
from roborsi.agents.tools.psm_planning import GoalRecipe, PlanningError
from roborsi.embodied.agent_loop.psm_backend import Caller
from roborsi.embodied.agent_loop.psm_config import AgentModel


WORLD = {"environment_id": "environment", "scene_id": "scene", "episode_id": "episode"}
CALLER = Caller("operator", "conversation", **WORLD, capabilities=frozenset({"run.read", "run.submit", "run.stop"}),
                authorization_epoch="epoch-1")
RECIPES = (GoalRecipe("navigate", "Navigate to the fridge.", "predicate/navigate", "1"),
           GoalRecipe("close", "Close the fridge door.", "predicate/close", "1"))
MODELS = {role: AgentModel("mock", f"test-{role}") for role in ("planner", "reviewer")}


class Provider:
    def __init__(self, choose):
        self.choose = choose
        self.calls = []

    def for_role(self, role):
        class Turn:
            async def chat(_, messages, **options):
                request = json.loads(messages[-1]["content"])
                assert options["tools"] == []
                self.calls.append((role, request))
                return SimpleNamespace(content=json.dumps(self.choose(role, request)), tool_calls=[], finish_reason="stop")
        return Turn()


def reply(request, **data):
    return {"request_id": request["request_id"], **data}


class HostFixture:
    """Small ABI fixture. The combined suite exercises the stock Actor and Host."""

    def __init__(self):
        self.caller = CALLER
        self.budget = {"action_steps": 64, "wall_ms": 45000, "replans": 4, "agent_calls": 4, "transport_retries": 2}
        self.snap = dict(state="IDLE", F=0, L=0, run_id=None, permit_generation=1,
                         handoff_ref=None, stopped_facts_ref=None, stop_receipt_ref=None)
        self.records = {}
        self.ops = []
        self.sequence = self.scope = self.plan = self.paused = self.terminal = None

    def current(self):
        return {**WORLD, "user_id": CALLER.user_id, "task_id": "CloseFridge", "revision": 1,
                "authorization_epoch": self.caller.authorization_epoch, "capabilities": list(self.caller.capabilities),
                "deployment_id": "cpu", "budget": dict(self.budget)}

    def proof(self, kind, record):
        ref = {"artifact_id": f"{kind}/{len(self.records)}", "sha256": f"{len(self.records) + 1:064x}"}
        self.records[kind, ref["artifact_id"]] = record
        return ref

    def read_m3_evidence(self, kind, ref, *, caller):
        assert caller.capabilities == {"run.read"}
        return self.records[kind, ref["artifact_id"]]

    def managed_status(self, *, caller):
        assert caller.capabilities == {"run.read"}
        return dict(self.snap)

    def submit_sequence(self, request, *, caller):
        assert caller.capabilities == {"run.submit"} and request["scope"] == WORLD
        self.ops.append("submit")
        self.sequence = request
        self.plan = self.proof("PlanSeal", {"origin": {"scope": WORLD, "deployment_id": "cpu"}, **request})
        return {"plan_ref": self.plan, "submission_id": request["submission_id"]}

    def accept(self, ordinal, revision):
        run_id = f"run-{len(self.ops)}"
        self.scope = {**WORLD, "task_id": "CloseFridge", "subtask_id": self.sequence["items"][ordinal]["subtask_id"],
                      "revision": revision, "run_id": run_id}
        self.snap.update(state="ACTIVE", run_id=run_id, permit_generation=self.snap["permit_generation"] + 1)
        self.terminal = None
        return {"kind": "accepted", "scope": dict(self.scope)}

    def reserve_sequence_item(self, plan, ordinal, *, expected_generation, expected_F, handoff_ref, caller):
        assert caller.capabilities == {"run.submit"} and plan == self.plan
        assert (expected_generation, expected_F, handoff_ref) == (
            self.snap["permit_generation"], self.snap["F"], self.snap["handoff_ref"],
        )
        self.ops.append(f"reserve-{ordinal}")
        return self.accept(ordinal, ordinal + 1)

    def finish(self, *, F, L, subgoal="unverified", task="unverified",
               execution="completed", reason="official_horizon", reconciliation="pending"):
        self.snap.update(state="ENDED", run_id=None, F=F, L=L)
        self.terminal = {
            "kind": "run_result", "scope": dict(self.scope), "execution": execution, "reason": reason,
            "completed_frontier": F, "consumed_frontier": L, "reconciliation": reconciliation,
            "subgoal": {"authority": "environment", "value": subgoal, "evidence": [{}]},
            "task": {"authority": "environment", "value": task, "evidence": [{}]},
        }
        return self.proof("W0RunResult", self.terminal)

    def handoff(self):
        terminal = self.finish(F=32, L=16, subgoal="achieved", reason="subgoal_verified_handoff")
        facts = self.proof("BoundaryFactsV1", {
            "predecessor_scope": dict(self.scope), "F": 32, "L": 16, "plan_ref": self.plan,
            "predecessor_terminal_ref": terminal,
        })
        boundary = self.proof("GoalAdvanceBoundaryV1", {
            "facts_ref": facts, "achieved_verdict_ref": self.proof("PredicateVerdict", {}),
            "next_plan_ordinal": 1, "next_revision": 2, "next_subtask_id": "m4-1",
        })
        self.snap.update(state="HANDOFF_READY", handoff_ref=boundary)

    def pause_sequence(self, plan, command_id, *, caller):
        assert plan == self.plan and caller.capabilities == {"run.stop"}
        if not self.paused:
            self.ops.append("pause")
            self.snap.update(state="PAUSED", F=5, L=0, permit_generation=self.snap["permit_generation"] + 1)
            proof = self.proof("PauseReceipt", {
                "scope": dict(self.scope), "F": 5, "L": 0, "pause_id": command_id,
                "ticket_disposition": "acknowledged", "stop_frontier": 16,
            })
            self.paused = {"state": "PAUSED", "run_id": self.scope["run_id"], "pause_id": command_id, "receipt": proof}
        return dict(self.paused)

    def resume_sequence(self, plan, pause_id, command_id, *, caller):
        assert (plan, pause_id) == (self.plan, self.paused["pause_id"])
        assert caller.capabilities == {"run.submit"}
        self.ops.append("resume")
        return {"state": "RESUMING", "command_id": command_id}

    def replan_sequence(self, plan, pause_id, command_id, *, caller):
        assert (plan, pause_id) == (self.plan, self.paused["pause_id"])
        assert caller.capabilities == {"run.submit"}
        self.ops.append("replan")
        return {"state": "RESUMING", "command_id": command_id}

    def switch_sequence_goal(self, plan, pause_id, command_id, *, caller, target_ordinal):
        assert (plan, pause_id, target_ordinal) == (self.plan, self.paused["pause_id"], 1)
        assert caller.capabilities == {"run.submit"}
        self.ops.append("switch_goal")
        return {"state": "RESUMING", "command_id": command_id}

    def stop_sequence(self, plan, command_id, *, caller):
        assert plan == self.plan and caller.capabilities == {"run.stop"}
        self.ops.append("stop")
        target = self.snap["run_id"]
        stop = self.proof("StopReceipt", {"plan_ref": self.plan, "original_run_id_or_null": target})
        self.snap.update(state="STOPPING", stop_receipt_ref=stop)
        return {"status": "STOPPING", "original_run_id_or_null": target, "stop_receipt_ref": stop}

    def stopped(self):
        terminal = self.finish(F=32, L=16, execution="stopped", reason="ordinary_stop")
        facts = self.proof("BoundaryFactsV1", {
            "predecessor_scope": dict(self.scope), "F": 32, "L": 16, "plan_ref": self.plan,
            "predecessor_terminal_ref": terminal,
        })
        self.snap.update(state="PARKED", stopped_facts_ref=facts)

    def continue_stopped_item(self, plan, command_id, *, caller, stopped_facts_ref, stop_receipt_ref):
        assert plan == self.plan and caller.capabilities == {"run.submit"}
        assert (stopped_facts_ref, stop_receipt_ref) == (self.snap["stopped_facts_ref"], self.snap["stop_receipt_ref"])
        self.ops.append("retry")
        return self.accept(0, self.scope["revision"])

    def run_control(self, record, caller):
        assert record["target"]["run_id"] == self.scope["run_id"] and caller.capabilities == {"run.read"}
        if record["operation"] == "result":
            return self.terminal
        return {"kind": "run_status", "scope": dict(self.scope), "state": "running",
                "reconciliation": "pending", "completed_frontier": self.snap["F"], "consumed_frontier": self.snap["L"]}


def session(tmp_path, choose=None, *, host=None, clock=None):
    host = host or HostFixture()
    provider = Provider(choose or (lambda role, r: reply(r, goals=["navigate", "close"])))
    extra = {} if clock is None else {"clock": clock}
    planning = PsmPlanning(host, CALLER, recipes=RECIPES, models=MODELS, state=tmp_path,
                           provider_factory=provider.for_role, **extra)
    return planning, host, provider


def begin(planning):
    return planning.start("Navigate to the fridge, then close the door.", "submission")["scope"]["run_id"]


def test_native_sequence_handoff_and_three_verdicts(tmp_path):
    planning, host, provider = session(tmp_path)
    a = begin(planning)
    assert [item["original_instruction"] for item in host.sequence["items"]] == [
        "Navigate to the fridge.", "Close the fridge door.",
    ]
    host.handoff()
    a_result = planning.result(a)
    assert (a_result["execution"], a_result["subgoal"], a_result["task"]) == ("completed", "achieved", "unverified")
    b = planning.advance(a)["scope"]["run_id"]
    with pytest.raises(PlanningError, match="stale_identity"):
        planning.advance(a)
    host.finish(F=48, L=32, task="achieved", reason="official_latch")
    b_result = planning.result(b)
    assert (b_result["execution"], b_result["subgoal"], b_result["task"]) == ("completed", "unverified", "achieved")
    assert b_result["usage"] == {"agent_calls": 1, "retries": 0, "replans": 0, "action_steps": 48}
    assert host.ops == ["submit", "reserve-0", "reserve-1"] and len(provider.calls) == 1


@pytest.mark.parametrize(("choose", "error"), [
    (lambda role, r: reply(r, goals=["open_unbound"]), "unsupported_goal"),
    (lambda role, r: reply(r, goals=["navigate"], scope=WORLD), "invalid_role_output"),
    (lambda role, r: reply(r, goals=["navigate"]) | {"request_id": "old"}, "stale_role_output"),
])
def test_rejected_role_output_never_submits(tmp_path, choose, error):
    planning, host, _ = session(tmp_path, choose)
    with pytest.raises(PlanningError, match=error):
        begin(planning)
    assert host.ops == []


@pytest.mark.parametrize("move", ["time", "revoke"])
def test_provider_output_is_fenced_by_time_or_epoch(tmp_path, move):
    now = [12.0]
    host = HostFixture()

    def choose(role, request):
        if move == "time":
            now[0] += 46
        else:
            host.caller = replace(CALLER, authorization_epoch="epoch-2")
        return reply(request, goals=["navigate"])

    planning, _, provider = session(tmp_path, choose, host=host, clock=lambda: now[0])
    with pytest.raises(PlanningError, match="budget_exhausted" if move == "time" else "forbidden"):
        begin(planning)
    assert not host.ops and len(provider.calls) == 1


@pytest.mark.parametrize("action", ["resume", "replan", "switch_goal"])
def test_confirmed_pause_is_a_one_use_recovery_input(tmp_path, action):
    planning, host, provider = session(
        tmp_path, lambda role, r: reply(r, goals=["navigate", "close"]) if role == "planner" else reply(r, action=action),
    )
    run_id = begin(planning)
    assert planning.pause(run_id, "p")["state"] == "PAUSED"
    assert planning.recover(run_id, "r", pause_id="p")["state"] == "RESUMING"
    with pytest.raises(PlanningError, match="conflict"):
        planning.recover(run_id, "r", pause_id="p")
    assert host.ops.count(action) == 1 and [role for role, _ in provider.calls] == ["planner", "reviewer"]
    review_prompt = provider.calls[-1][1]
    assert set(review_prompt) == {"request_id", "purpose", "execution", "F", "L", "goal", "options"}


def test_foreign_pause_and_unknown_terminal_refuse_recovery(tmp_path):
    planning, host, provider = session(tmp_path)
    run_id = begin(planning)
    paused = planning.pause(run_id, "p")
    host.records["PauseReceipt", paused["receipt"]["artifact_id"]]["scope"] = {**host.scope, "revision": 2}
    with pytest.raises(PlanningError, match="reconcile_required"):
        planning.recover(run_id, "r", pause_id="p")
    host.finish(F=5, L=0, task="achieved", reason="action_outcome_unknown",
                execution="failed", reconciliation="required")
    host.snap["state"] = "QUARANTINED"
    with pytest.raises(PlanningError, match="reconcile_required"):
        planning.recover(run_id, "unknown")
    result = planning.result(run_id)
    assert result["task"] == result["subgoal"] == "unverified"
    assert len(provider.calls) == 1 and host.ops == ["submit", "reserve-0", "pause"]


def test_verified_stopped_run_retries_only_its_own_item(tmp_path):
    planning, host, _ = session(
        tmp_path, lambda role, r: reply(r, goals=["navigate", "close"]) if role == "planner" else reply(r, action="retry"),
    )
    run_id = begin(planning)
    assert planning.stop("stop")["status"] == "STOPPING"
    host.stopped()
    renewed = planning.recover(run_id, "continue")["scope"]
    assert renewed["run_id"] != run_id and (renewed["revision"], renewed["subtask_id"]) == (1, "m4-0")
    assert host.ops == ["submit", "reserve-0", "stop", "retry"]


def test_real_provider_call_budget_is_not_raised_for_recovery(tmp_path):
    host = HostFixture()
    host.budget["agent_calls"] = 1
    planning, _, provider = session(tmp_path, host=host)
    run_id = begin(planning)
    planning.pause(run_id, "p")
    with pytest.raises(PlanningError, match="budget_exhausted"):
        planning.recover(run_id, "r", pause_id="p")
    assert len(provider.calls) == 1 and host.ops[-1] == "pause"


def test_stop_fences_blocked_reviewer_without_waiting(tmp_path):
    entered, released = Event(), Event()

    def choose(role, request):
        if role == "planner":
            return reply(request, goals=["navigate", "close"])
        entered.set()
        assert released.wait(6)
        return reply(request, action="resume")

    planning, host, _ = session(tmp_path, choose)
    run_id = begin(planning)
    planning.pause(run_id, "p")
    failures = []

    def recover():
        try:
            planning.recover(run_id, "r", pause_id="p")
        except PlanningError as failure:
            failures.append(failure.code)

    worker = Thread(target=recover)
    worker.start()
    try:
        assert entered.wait(4)
        assert planning.stop("stop")["status"] == "STOPPING"
        assert worker.is_alive()
    finally:
        released.set()
        worker.join(6)
    assert failures == ["stale_role_output"] and host.ops[-1] == "stop"
