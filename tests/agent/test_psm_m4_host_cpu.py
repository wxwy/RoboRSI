"""Opt-in CPU integration of the existing PSM Bridge, AgentHost and native Policy."""

from contextlib import contextmanager
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from threading import Event, Thread

import pytest

if os.environ.get("PSM_M4_STOCK_CPU") != "1":
    pytest.skip("the fixed M3 CPU source stack is required", allow_module_level=True)

from fastapi.testclient import TestClient

from agent_host import AgentHost
from b5_pause_fixture import FifthCommitInterlock
from cpu_host import BUDGET, managed_cpu_case, result_for
from managed_host_cases import wait_for
from policy_runtime.runner import _ActorRun
from test_actual_join import end_and_confirm
from test_b5_pause_fixture import natural_navigation, next_receipt
from test_frontiers import physical_receipts, run_models

from roborsi.agents.roles.manager.psm import PsmManager
from roborsi.agents.roles.manager.psm_planning import PsmPlanning, mount_psm_planning
from roborsi.agents.tools.psm_planning import GoalRecipe, PlanningError
from roborsi.channels.agent.psm_bridge import bridge_key, create_app
from roborsi.embodied.agent_loop.psm_backend import PsmBackend
from roborsi.embodied.agent_loop.psm_config import AgentModel, PsmConfig


_HOST = None


def cpu_host_factory():
    assert type(_HOST) is AgentHost
    return _HOST


def save(name, evidence):
    directory = os.environ.get("PSM_M4_EVIDENCE")
    if directory:
        (Path(directory) / (name + ".json")).write_text(
            json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )


class CPUProvider:
    def __init__(self, recovery="replan", *, block=None):
        self.recovery, self.block = recovery, block
        self.entered, self.release = Event(), Event()
        self.calls = []

    def for_role(self, role):
        class Turn:
            async def chat(_, messages, **options):
                request = json.loads(messages[-1]["content"])
                assert options["tools"] == []
                self.calls.append(role)
                if self.block == role:
                    self.entered.set()
                    assert self.release.wait(15), "fixture did not release the CPU Provider"
                value = {"goals": ["navigate", "close"]} if role == "planner" else {"action": self.recovery}
                return SimpleNamespace(content=json.dumps({"request_id": request["request_id"], **value}),
                                       tool_calls=[], finish_reason="stop")
        return Turn()


@contextmanager
def bridge(tmp_path, monkeypatch, provider, *, agent_calls=5):
    monkeypatch.setitem(BUDGET, "agent_calls", agent_calls)
    with managed_cpu_case(tmp_path, "normal") as case:
        case.env.success_at = 64
        sources = natural_navigation(case)
        monkeypatch.setattr(sys.modules[__name__], "_HOST", case.host)
        models = {role: AgentModel("mock", "m4-cpu") for role in ("manager", "planner", "engineer", "reviewer")}
        config = PsmConfig(tmp_path / "bridge_state", __name__ + ":cpu_host_factory", {}, models, "disabled", "m4-cpu")
        backend = PsmBackend()
        backend.configure(config)
        manager = PsmManager(backend, config)
        caller, _ = manager.context("owner")
        recipes = tuple(GoalRecipe(**{k: item[k] for k in (
            "goal_kind", "original_instruction", "predicate_id", "predicate_version",
        )}) for item in case.proposal["items"])
        controller = PsmPlanning(case.host, caller, recipes=recipes, models=models, state=config.state,
                                 provider_factory=provider.for_role)
        app = create_app(config)
        dependencies = next(route.dependencies for route in app.routes if route.path == "/message")

        def admitted_session(session):
            if session != caller.conversation_id:
                raise PlanningError("forbidden")
            return controller

        mount_psm_planning(app, admitted_session, dependencies=dependencies)
        with TestClient(app) as client:
            auth = {"Authorization": "Bearer " + bridge_key(config)}

            def command(operation, *, expected=200, **params):
                response = client.post("/planning", headers=auth,
                                       json={"operation": operation, "session": "owner", **params})
                assert response.status_code == expected, response.text
                return response.json()

            yield case, sources, client, auth, command


def start(command, **kwargs):
    return command("start", instruction="Navigate to the fridge, then close the door.",
                   submission_id="m4-plan", **kwargs)


def begin_b(case, command, before_b=None):
    a = start(command)
    a_id = a["scope"]["run_id"]
    assert result_for(case, a)["reason"] == "subgoal_verified_handoff"
    a_result = command("result", run_id=a_id)
    assert (a_result["F"], a_result["L"], a_result["subgoal"], a_result["task"]) == (32, 16, "achieved", "unverified")
    physical_receipts(case, a, 0, 32)
    if before_b is not None:
        before_b(a)
    b = command("advance", run_id=a_id)
    assert b["scope"]["revision"] == 2
    return a, b


@pytest.mark.parametrize("scenario", ["success", "replan", "unknown", "stop"])
def test_stock_bridge_sequence_and_recovery(tmp_path, monkeypatch, scenario):
    provider = CPUProvider(block="reviewer" if scenario == "stop" else None)
    with bridge(tmp_path, monkeypatch, provider) as (case, sources, client, auth, command):
        assert client.post("/planning", json={"operation": "stop", "command_id": "x"}).status_code == 401
        assert client.post("/planning", headers=auth, json={
            "operation": "stop", "session": "owner", "command_id": "x", "authorization_epoch": "untrusted",
        }).status_code == 422
        gates = []

        def arm(a):
            if scenario != "success":
                gate = FifthCommitInterlock(episode_id=a["scope"]["episode_id"], subtask_id="m4-1", start_frontier=32)
                monkeypatch.setattr(_ActorRun, "m3_boundary", gate.install(_ActorRun.m3_boundary))
                gates.append(gate)

        a, b = begin_b(case, command, arm)
        run_id = b["scope"]["run_id"]
        if gates:
            gate = gates[0]
            try:
                assert gate.reached.wait(12)
                assert gate.committed.scope.run_id == run_id and len(case.env.commands) == 37
                assert next_receipt(case, b, 37) is None
                if scenario == "unknown":
                    monkeypatch.setattr(sources, "_pause", lambda lookup: None)
                assert command("pause", run_id=run_id, command_id="b-pause")["state"] == "PAUSING"
            finally:
                gate.released.set()
        stop_reply = None
        if scenario in {"replan", "stop"}:
            paused = wait_for(lambda: command("pause", run_id=run_id, command_id="b-pause"),
                              lambda value: value["state"] == "PAUSED", "M4 bridge confirmed PauseReceipt")
            receipt = case.host.read_m3_evidence("PauseReceipt", paused["receipt"], caller=case.caller)
            assert (receipt["F"], receipt["L"]) == (37, 32)
            if scenario == "replan":
                admitted = command("recover", run_id=run_id, command_id="b-replan", pause_id="b-pause")
                assert admitted["state"] == "RESUMING" and admitted["mode"] == "replan"
                replay = command("recover", run_id=run_id, command_id="b-replan", pause_id="b-pause", expected=409)
                assert replay == {"detail": "conflict"}
            else:
                replies = []
                def recover():
                    replies.append(command("recover", run_id=run_id, command_id="stale-reviewer",
                                           pause_id="b-pause", expected=409))
                worker = Thread(target=recover)
                worker.start()
                try:
                    assert provider.entered.wait(8)
                    response = client.post(f"/runs/{run_id}/stop?session=owner", headers=auth)
                    stop_reply = response.json()
                    assert response.status_code == 200 and stop_reply.get("kind") != "error", stop_reply
                    assert worker.is_alive()
                finally:
                    provider.release.set()
                    worker.join(12)
                assert replies == [{"detail": "stale_role_output"}]
        native = result_for(case, b)
        result = command("result", run_id=run_id)
        rows = run_models(case, b)
        if scenario in {"success", "replan"}:
            assert (native["execution"], native["reason"], result["task"]) == ("completed", "official_latch", "achieved")
            assert len(case.env.commands) == 64
            physical_receipts(case, b, 32, 64)
            assert rows[0]["history_source_steps"] == list(range(16, 32))
            if scenario == "replan":
                assert [row["F"] for row in rows] == [32, 37, 53]
                assert rows[1]["history_source_steps"] == list(range(32, 37))
                assert rows[2]["history_source_steps"] == list(range(37, 53))
                assert rows[1]["request_key"] != rows[0]["request_key"]
                sixth = next_receipt(case, b, 37)
                assert sixth.command.chunk_index == 0 and sixth.command.request.request_key == rows[1]["request_key"]
            else:
                assert [row["F"] for row in rows] == [32, 48]
                assert rows[1]["history_source_steps"] == list(range(32, 48))
        else:
            assert result["task"] == "unverified" and len(case.env.commands) == 37
            assert [row["F"] for row in rows] == [32] and next_receipt(case, b, 37) is None
            if scenario == "unknown":
                rejected = command("recover", run_id=run_id, command_id="unknown", pause_id="b-pause", expected=409)
                assert rejected == {"detail": "reconcile_required"}
                assert native["reason"] == "reconcile_required"
            else:
                assert native["reason"] == "ordinary_stop"
        assert provider.calls == (["planner", "reviewer"] if scenario in {"replan", "stop"} else ["planner"])
        assert case.env.resets == 1
        ended = end_and_confirm(case)
        save(scenario, {"A": a["scope"], "B": b["scope"], "outcome": result, "provider_calls": provider.calls,
                        "models": rows, "stop_reply": stop_reply, "stock_end_ref": ended["end_ref"]})


@pytest.mark.parametrize("scenario", ["budget", "revoke"])
def test_stock_bridge_rejects_without_admission(tmp_path, monkeypatch, scenario):
    provider = CPUProvider(block="planner" if scenario == "revoke" else None)
    with bridge(tmp_path, monkeypatch, provider, agent_calls=0 if scenario == "budget" else 5) as (case, _, _, _, command):
        if scenario == "budget":
            denied = start(command, expected=409)
            assert denied == {"detail": "budget_exhausted"} and provider.calls == []
        else:
            replies = []
            worker = Thread(target=lambda: replies.append(start(command, expected=403)))
            worker.start()
            try:
                assert provider.entered.wait(8)
                owner = case.host.revoke_execution(case.caller.authorization_epoch, "c3-m4-revoke", owner=case.owner)
                assert owner["authorization_epoch"] != case.caller.authorization_epoch
            finally:
                provider.release.set()
                worker.join(12)
            assert replies == [{"detail": "forbidden"}]
            denied = replies[0]
        assert case.env.commands == []
        assert case.host._m3.snapshot()["F"] == 0
        ended = end_and_confirm(case)
        save(scenario, {"reply": denied, "provider_calls": provider.calls, "w1_steps": 0,
                        "stock_end_ref": ended["end_ref"]})


def test_stock_retry_of_verified_stopped_item(tmp_path, monkeypatch):
    provider = CPUProvider(recovery="retry")
    with bridge(tmp_path, monkeypatch, provider) as (case, _, _, _, command):
        reached, released = Event(), Event()

        def arm(a):
            original = _ActorRun.m3_boundary

            def before_next_prediction(control, *, frontier, stage):
                if (control.run.scope["subtask_id"] == "m4-1" and frontier == 48 and stage != "before_action"
                        and not reached.is_set()):
                    assert control.runtime._transport.local.frontiers() == (48, 32)
                    reached.set()
                    assert released.wait(15)
                return original(control, frontier=frontier, stage=stage)

            monkeypatch.setattr(_ActorRun, "m3_boundary", before_next_prediction)

        _, b = begin_b(case, command, arm)
        try:
            assert reached.wait(12)
            stopping = command("stop", command_id="stop-before-next-chunk")
            assert stopping["original_run_id_or_null"] == b["scope"]["run_id"]
        finally:
            released.set()
        stopped = result_for(case, b)
        assert (stopped["reason"], stopped["completed_frontier"], stopped["consumed_frontier"]) == ("ordinary_stop", 48, 32)
        actual_cut = case.host.managed_status(caller=case.caller)
        assert actual_cut["state"] == "PARKED" and actual_cut["stopped_facts_ref"] is not None
        retry = command("recover", run_id=b["scope"]["run_id"], command_id="retry-b")
        assert retry["scope"]["run_id"] != b["scope"]["run_id"]
        assert retry["scope"]["revision"] == b["scope"]["revision"] == 2
        assert result_for(case, retry)["reason"] == "official_latch"
        projection = command("result", run_id=retry["scope"]["run_id"])
        assert projection["task"] == "achieved" and projection["usage"]["retries"] == 1
        physical_receipts(case, b, 32, 48)
        physical_receipts(case, retry, 48, 64)
        model, = run_models(case, retry)
        assert model["history_source_steps"] == list(range(32, 48)) and not model["reset"]
        assert provider.calls == ["planner", "reviewer"] and len(case.env.commands) == 64 and case.env.resets == 1
        ended = end_and_confirm(case)
        save("retry", {"cut": actual_cut, "stopped": stopped, "renewed_run": retry["scope"],
                       "outcome": projection, "model": model, "stock_end_ref": ended["end_ref"]})
