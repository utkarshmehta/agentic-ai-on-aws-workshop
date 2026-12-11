from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from threading import Barrier

import pytest

from campus_helpdesk.team import (
    WorkerRequestController,
    WorkerToolCallLimit,
    _agent_text,
    communication_context,
    communication_fallback,
    persist_worker_result,
    route_summary,
    run_with_communication_guard,
)
from campus_helpdesk.team_state import (
    InMemoryStateStore,
    StateConflictError,
)
from campus_helpdesk.tools import search_rulebooks_parallel


def test_state_store_versions_updates_and_rejects_stale_writes():
    store = InMemoryStateStore()
    initial = store.create("request-1", {"question": "Can I register?"})

    updated = store.update(
        "request-1",
        expected_version=initial.version,
        changes={"records_result": "CGPA 7.4"},
    )
    assert updated.version == 1
    assert store.read("request-1").values["records_result"] == "CGPA 7.4"

    with pytest.raises(StateConflictError, match="not 0"):
        store.update("request-1", expected_version=0, changes={"reply": "stale"})
    assert store.read("request-1").version == 1


def test_policy_rulebooks_are_searched_concurrently_and_merged(
    tmp_path, monkeypatch
):
    paths = [tmp_path / f"{name}.md" for name in ("placement", "academics", "hostel")]
    for path in paths:
        path.write_text("# rules", encoding="utf-8")
    barrier = Barrier(3)

    def wait_for_other_searches(path, terms):
        barrier.wait(timeout=3)
        return 1, path.name, f"Matched {path.stem}"

    monkeypatch.setattr("campus_helpdesk.tools._search_rulebook", wait_for_other_searches)
    merged = search_rulebooks_parallel("eligibility", policy_dir=tmp_path)

    assert merged.index("academics.md") < merged.index("hostel.md")
    assert merged.index("hostel.md") < merged.index("placement.md")
    assert "Matched placement" in merged
    assert "Matched academics" in merged
    assert "Matched hostel" in merged


def test_communication_guard_ignores_orchestrator_reply_and_routes_last():
    store = InMemoryStateStore()
    store.create("request-2", {"worker_calls": []})
    communication_calls = []

    def stand_in_orchestrator():
        snapshot = store.read("request-2")
        store.update(
            "request-2",
            expected_version=snapshot.version,
            changes={"worker_calls": ["Records", "Policy", "Eligibility"]},
        )
        return "Orchestrator must never answer the student."

    def communication_worker():
        communication_calls.append("called")
        snapshot = store.read("request-2")
        store.update(
            "request-2",
            expected_version=snapshot.version,
            changes={
                "communication_result": "Reply written by Communication.",
                "worker_calls": [*snapshot.values["worker_calls"], "Communication"],
            },
        )
        return "Reply written by Communication."

    reply, worker_calls = run_with_communication_guard(
        store,
        "request-2",
        stand_in_orchestrator,
        communication_worker,
    )

    assert reply == "Reply written by Communication."
    assert communication_calls == ["called"]
    assert route_summary(worker_calls) == (
        "Route: Orchestrator -> Records -> Policy -> Eligibility -> Communication"
    )


def test_worker_tool_limit_stops_a_repeating_tool(capsys):
    class AgentStub:
        def __init__(self):
            self.cancelled = False

        def cancel(self, *, after_current_tools=False):
            assert after_current_tools
            self.cancelled = True

    store = InMemoryStateStore()
    store.create("request-6", {"worker_calls": []})
    stop_calls = []
    controller = WorkerRequestController(
        store,
        "request-6",
        lambda: stop_calls.append("stopped"),
    )
    agent = AgentStub()
    limit = WorkerToolCallLimit(
        "Records",
        max_calls=3,
        on_limit=controller.stop_for_worker_tool_limit,
    )
    executed_calls = 0
    cancelled_calls = 0

    def records_worker():
        nonlocal executed_calls, cancelled_calls
        for _ in range(132):
            event = SimpleNamespace(agent=agent, cancel_tool=False)
            limit(event)
            if event.cancel_tool:
                cancelled_calls += 1
            else:
                executed_calls += 1
        persist_worker_result(
            store,
            "request-6",
            "Records",
            "Record facts retrieved.",
            {"record_facts": "CGPA 7.4; no active backlogs."},
        )
        return "Record facts retrieved."

    def stand_in_orchestrator():
        controller.run("Records", records_worker)
        assert controller.routing_closed

    def communication_worker():
        assert store.read("request-6").values["record_facts"] == (
            "CGPA 7.4; no active backlogs."
        )
        persist_worker_result(
            store,
            "request-6",
            "Communication",
            "Reply from available evidence.",
            {},
        )
        return "Reply from available evidence."

    reply, worker_calls = run_with_communication_guard(
        store,
        "request-6",
        stand_in_orchestrator,
        communication_worker,
    )

    assert agent.cancelled
    assert limit.reached
    assert executed_calls == 3
    assert cancelled_calls == 129
    assert stop_calls == ["stopped"]
    assert reply == "Reply from available evidence."
    assert worker_calls == ("Records", "Communication")
    assert "Tool-call limit reached (3); ending the request." in capsys.readouterr().out


def test_request_worker_limit_returns_cached_result_and_finishes_with_communication(
    capsys,
):
    store = InMemoryStateStore()
    store.create("request-4", {"worker_calls": []})
    stop_calls = []
    model_calls = []
    controller = WorkerRequestController(
        store,
        "request-4",
        lambda: stop_calls.append("stopped"),
        max_calls=2,
    )
    results = []

    def records_worker():
        model_calls.append("Records")
        persist_worker_result(
            store,
            "request-4",
            "Records",
            "CGPA 7.4; no active backlogs.",
            {"record_facts": "CGPA 7.4; no active backlogs."},
        )
        return "CGPA 7.4; no active backlogs."

    def stand_in_orchestrator():
        for _ in range(132):
            results.append(controller.run("Records", records_worker))
            if controller.routing_closed:
                break

    def communication_worker():
        persist_worker_result(
            store,
            "request-4",
            "Communication",
            "Reply based on the stored record.",
            {},
        )
        return "Reply based on the stored record."

    reply, worker_calls = run_with_communication_guard(
        store,
        "request-4",
        stand_in_orchestrator,
        communication_worker,
    )

    assert model_calls == ["Records"]
    assert results == [
        "CGPA 7.4; no active backlogs.",
        "CGPA 7.4; no active backlogs.",
        "Worker-call limit reached; routing stopped.",
    ]
    assert controller.limit_reached
    assert stop_calls == ["stopped"]
    assert reply == "Reply based on the stored record."
    assert worker_calls == ("Records", "Communication")
    assert route_summary(worker_calls) == (
        "Route: Orchestrator -> Records -> Communication"
    )
    assert "Worker-call limit reached (2); ending routing." in capsys.readouterr().out


def test_communication_request_closes_routing_and_is_idempotent():
    store = InMemoryStateStore()
    store.create("request-5", {"worker_calls": []})
    stop_calls = []
    model_calls = []
    controller = WorkerRequestController(
        store,
        "request-5",
        lambda: stop_calls.append("stopped"),
    )

    def communication_worker():
        model_calls.append("Communication")
        persist_worker_result(
            store,
            "request-5",
            "Communication",
            "Final reply.",
            {},
        )
        return "Final reply."

    def records_worker():
        model_calls.append("Records")
        return "This worker must not run."

    def stand_in_orchestrator():
        first = controller.run("Communication", communication_worker)
        second = controller.run("Communication", communication_worker)
        assert first == second == "Final reply."
        for _ in range(132):
            controller.run("Records", records_worker)

    reply, worker_calls = run_with_communication_guard(
        store,
        "request-5",
        stand_in_orchestrator,
        communication_worker,
    )

    assert reply == "Final reply."
    assert worker_calls == ("Communication",)
    assert model_calls == ["Communication"]
    assert stop_calls == ["stopped"]


def test_agent_text_extracts_only_the_assistant_text():
    class AgentStub:
        def __call__(self, prompt):
            assert prompt == "request"
            return SimpleNamespace(
                message={
                    "content": [
                        {
                            "text": (
                                "<thinking>Private model reasoning.</thinking>\n"
                                "Student-facing text."
                            )
                        }
                    ]
                }
            )

    assert _agent_text(AgentStub(), "request") == "Student-facing text."


def test_communication_uses_only_shared_evidence():
    context = communication_context(
        {
            "question": "Am I eligible?",
            "record_facts": "CGPA 7.4; no active backlogs.",
            "policy_facts": "Minimum CGPA 7.0; no active backlogs.",
            "eligibility_result": "Eligible.",
            "records_result": "Invented final-year requirement.",
            "policy_result": "Unsupported rule summary.",
        }
    )

    assert context == {
        "question": "Am I eligible?",
        "record_facts": "CGPA 7.4; no active backlogs.",
        "policy_facts": "Minimum CGPA 7.0; no active backlogs.",
        "eligibility_result": "Eligible.",
    }


def test_communication_does_not_decide_eligibility_without_worker_result():
    result = communication_fallback(
        {"question": "Am I eligible for next week's placement drive?"}
    )

    assert result == (
        "Eligibility has not been checked yet. I can't give a decision "
        "until the Eligibility worker checks the record against the policy."
    )
    assert communication_fallback(
        {"question": "What is the hostel fee refund rule?"}
    ) is None


def test_concurrent_worker_updates_retry_and_preserve_both_results(capsys):
    class ConcurrentReadStore(InMemoryStateStore):
        def __init__(self):
            super().__init__()
            self.initial_reads = Barrier(2)

        def read(self, request_id):
            snapshot = super().read(request_id)
            if snapshot.version == 0:
                self.initial_reads.wait(timeout=3)
            return snapshot

    store = ConcurrentReadStore()
    store.create("request-3", {"worker_calls": []})
    workers = (
        ("Records", "CGPA 7.4; no active backlogs.", {"record_facts": "CGPA 7.4"}),
        ("Policy", "Minimum CGPA 7.0; no active backlogs.", {"policy_facts": "Minimum CGPA 7.0"}),
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                persist_worker_result,
                store,
                "request-3",
                worker_name,
                result,
                evidence,
            )
            for worker_name, result, evidence in workers
        ]
        for future in futures:
            future.result(timeout=3)

    snapshot = store.read("request-3")
    assert snapshot.version == 2
    assert snapshot.values["records_result"] == workers[0][1]
    assert snapshot.values["policy_result"] == workers[1][1]
    assert snapshot.values["record_facts"] == "CGPA 7.4"
    assert snapshot.values["policy_facts"] == "Minimum CGPA 7.0"
    assert set(snapshot.values["worker_calls"]) == {"Records", "Policy"}
    assert "State conflict; retrying update" in capsys.readouterr().out
