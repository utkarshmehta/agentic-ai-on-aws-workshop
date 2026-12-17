import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from threading import Barrier

import pytest
from strands import Agent
from strands.models import Model

from campus_helpdesk.team import (
    COMMUNICATION_PROMPT,
    ELIGIBILITY_PROMPT,
    ORCHESTRATOR_PROMPT,
    POLICY_PROMPT,
    RECORDS_PROMPT,
    MAX_WORKER_TOOL_CALLS,
    Orchestrator,
    WorkerRequestController,
    WorkerToolCallLimit,
    _agent_text,
    communication_context,
    communication_fallback,
    emit,
    merge_policy_facts,
    persist_worker_result,
    route_summary,
    run_with_communication_guard,
)
from campus_helpdesk.team_state import (
    InMemoryStateStore,
    StateConflictError,
)
from campus_helpdesk.tools import search_rulebooks_parallel


@dataclass(frozen=True)
class ScriptedToolCall:
    name: str
    arguments: dict[str, object]


class ScriptedModel(Model):
    """A local Strands model double that emits scripted stream events."""

    def __init__(self, respond):
        self.respond = respond
        self.config = {"model_id": "scripted-test-model"}
        self.calls: list[str] = []
        self.calls_by_prompt: dict[str, int] = {}

    def update_config(self, **model_config):
        self.config.update(model_config)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        if False:
            yield {}
        raise AssertionError("Structured output is not used in these tests.")

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        prompt = system_prompt or ""
        call_number = self.calls_by_prompt.get(prompt, 0)
        self.calls_by_prompt[prompt] = call_number + 1
        self.calls.append(prompt)
        response = self.respond(prompt, call_number)

        yield {"messageStart": {"role": "assistant"}}
        if isinstance(response, ScriptedToolCall):
            yield {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {
                        "toolUse": {
                            "toolUseId": f"scripted-{len(self.calls)}",
                            "name": response.name,
                        }
                    },
                }
            }
            yield {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": json.dumps(response.arguments)}},
                }
            }
            stop_reason = "tool_use"
        else:
            yield {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {},
                }
            }
            yield {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"text": response},
                }
            }
            stop_reason = "end_turn"
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": stop_reason}}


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


def test_communication_prompt_requires_evidence_and_plain_text():
    assert "Do not infer dates, deadlines, exceptions, or advice" in COMMUNICATION_PROMPT
    assert "no tables, bold or heading markers, or emoji" in COMMUNICATION_PROMPT
    assert "short hyphen lists are fine" in COMMUNICATION_PROMPT


def test_emit_removes_bold_and_code_markers_only_from_display(capsys):
    message = "**Decision**: `Eligible`"

    emit("Eligibility", message)

    assert message == "**Decision**: `Eligible`"
    assert "[Eligibility] Decision: Eligible" in capsys.readouterr().out


def test_real_agents_construct_with_a_scripted_strands_model(monkeypatch):
    model = ScriptedModel(lambda prompt, call_number: "unused")
    monkeypatch.setattr("campus_helpdesk.team.make_model", lambda: model)
    team = Orchestrator()
    store = InMemoryStateStore()
    store.create("request-6", {"worker_calls": []})
    controller = WorkerRequestController(store, "request-6", lambda: None)

    orchestrator = Agent(
        name="Orchestrator",
        model=model,
        system_prompt=ORCHESTRATOR_PROMPT,
        tools=team._worker_tools("request-6", controller),
        callback_handler=None,
    )
    workers = [
        team._make_worker(
            name,
            "request-6",
            {},
            WorkerToolCallLimit(name) if name in ("Records", "Policy") else None,
        )
        for name in ("Records", "Policy", "Eligibility", "Communication")
    ]

    assert isinstance(orchestrator, Agent)
    assert all(isinstance(worker, Agent) for worker in workers)
    assert orchestrator.name == "Orchestrator"
    assert [worker.name for worker in workers] == [
        "Records",
        "Policy",
        "Eligibility",
        "Communication",
    ]
    assert model.calls == []


def test_real_worker_stops_repeating_tool_at_its_limit(monkeypatch, capsys):
    model = ScriptedModel(
        lambda prompt, call_number: ScriptedToolCall("get_student_record", {})
    )
    monkeypatch.setattr("campus_helpdesk.team.make_model", lambda: model)
    store = InMemoryStateStore()
    store.create(
        "request-7",
        {
            "question": "Am I eligible for next week's placement drive?",
            "student_id": "STU-1047",
            "worker_calls": [],
        },
    )
    team = Orchestrator(store)

    result = team._run_worker("Records", "request-7")
    output = capsys.readouterr().out
    snapshot = store.read("request-7")

    assert model.calls_by_prompt[RECORDS_PROMPT] == MAX_WORKER_TOOL_CALLS
    assert output.count("Tool call: get_student_record") == MAX_WORKER_TOOL_CALLS
    assert "Tool-call limit reached (3); stopping this worker." in output
    assert snapshot.values["record_facts"] == (
        "Aarav is in 3rd year of Computer Science; attendance: 86%; "
        "CGPA: 7.4; active backlogs: 0."
    )
    assert result == "Tool-call limit reached; use any evidence already collected."


def test_real_orchestrator_continues_after_worker_limit_and_ends_at_communication(
    monkeypatch,
    capsys,
):
    routes = (
        "records_worker",
        "policy_worker",
        "eligibility_worker",
        "communication_worker",
    )

    def respond(prompt, call_number):
        if prompt == ORCHESTRATOR_PROMPT:
            return ScriptedToolCall(routes[call_number], {})
        if prompt == RECORDS_PROMPT:
            return ScriptedToolCall("get_student_record", {})
        if prompt == POLICY_PROMPT:
            queries = ("placement", "hostel refund", "placement")
            return ScriptedToolCall("search_rulebooks", {"query": queries[call_number]})
        if prompt == ELIGIBILITY_PROMPT:
            return "Eligible under the placement rule."
        if prompt == COMMUNICATION_PROMPT:
            return "Yes. Register by Friday at 5 pm."
        raise AssertionError(f"Unexpected system prompt: {prompt}")

    model = ScriptedModel(respond)
    monkeypatch.setattr("campus_helpdesk.team.make_model", lambda: model)
    class CapturingStateStore(InMemoryStateStore):
        request_id: str | None = None

        def create(self, request_id, values):
            self.request_id = request_id
            return super().create(request_id, values)

    store = CapturingStateStore()
    team = Orchestrator(store)

    result = team.handle(
        "Am I eligible for placement if I need a hostel refund?",
        "STU-1047",
    )
    output = capsys.readouterr().out
    assert store.request_id is not None
    snapshot = store.read(store.request_id)

    assert result.worker_calls == (
        "Records",
        "Policy",
        "Eligibility",
        "Communication",
    )
    assert result.reply == "Yes. Register by Friday at 5 pm."
    assert model.calls_by_prompt[ORCHESTRATOR_PROMPT] == 4
    assert model.calls_by_prompt[RECORDS_PROMPT] == MAX_WORKER_TOOL_CALLS
    assert model.calls_by_prompt[POLICY_PROMPT] == MAX_WORKER_TOOL_CALLS
    assert "placement.md:" in snapshot.values["policy_facts"]
    assert "hostel.md:" in snapshot.values["policy_facts"]
    assert snapshot.values["policy_facts"].count("placement.md:") == 1
    assert snapshot.values["policy_facts"].count("hostel.md:") == 1
    assert output.count(
        "Route: Orchestrator -> Records -> Policy -> Eligibility -> Communication"
    ) == 1


def test_policy_fact_merge_keeps_distinct_rulebooks_once():
    placement = "placement.md:\n# Placement\nMinimum CGPA 7.0."
    hostel = "hostel.md:\n# Hostel\nRefund rules."

    merged = merge_policy_facts(placement, f"{hostel}\n\n{placement}")

    assert merged == f"{placement}\n\n{hostel}"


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


def load_team_main():
    path = Path(__file__).resolve().parents[1] / "04_team" / "main.py"
    spec = importlib.util.spec_from_file_location("workshop_team_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chat_asks_for_the_student_id_before_each_question(monkeypatch):
    module = load_team_main()
    calls = []

    class FakeTeam:
        def handle(self, question, student_id):
            calls.append((question, student_id))

    monkeypatch.setattr(module, "Orchestrator", FakeTeam)
    monkeypatch.setattr(module, "configure_console_encoding", lambda: None)
    typed = iter(["", "First question", " stu-5259 ", "Second question", "", "Third question", "", ""])
    monkeypatch.setattr("builtins.input", lambda: next(typed))

    module.main(["--chat"])

    assert calls == [
        ("First question", "STU-1047"),
        ("Second question", "STU-5259"),
        ("Third question", "STU-5259"),
    ]


def test_chat_ends_when_input_runs_out(monkeypatch):
    module = load_team_main()
    monkeypatch.setattr(module, "Orchestrator", lambda: None)
    monkeypatch.setattr(module, "configure_console_encoding", lambda: None)

    def no_more_input():
        raise EOFError

    monkeypatch.setattr("builtins.input", no_more_input)

    module.main(["--chat", "--student-id", "STU-2083"])


def test_real_worker_that_skips_its_tool_is_asked_once_more(monkeypatch, capsys):
    answers = ("No student-record lookup tool is available.", ScriptedToolCall("get_student_record", {}),
               "Aarav: CGPA 7.4, no active backlogs.")
    model = ScriptedModel(lambda prompt, call_number: answers[call_number])
    monkeypatch.setattr("campus_helpdesk.team.make_model", lambda: model)
    store = InMemoryStateStore()
    store.create("request-8", {"question": "Am I eligible?", "student_id": "STU-1047", "worker_calls": []})

    result = Orchestrator(store)._run_worker("Records", "request-8")
    output = capsys.readouterr().out

    assert "Answered without calling get_student_record; asking once more." in output
    assert output.count("Tool call: get_student_record") == 1
    assert store.read("request-8").values["record_facts"].startswith("Aarav is in 3rd year")
    assert result == "Aarav: CGPA 7.4, no active backlogs."


def test_real_worker_that_skips_its_tool_twice_is_not_asked_a_third_time(monkeypatch, capsys):
    model = ScriptedModel(lambda prompt, call_number: "No tool is available.")
    monkeypatch.setattr("campus_helpdesk.team.make_model", lambda: model)
    store = InMemoryStateStore()
    store.create("request-9", {"question": "Am I eligible?", "student_id": "STU-1047", "worker_calls": []})

    Orchestrator(store)._run_worker("Records", "request-9")

    assert model.calls_by_prompt[RECORDS_PROMPT] == 2
    assert "record_facts" not in store.read("request-9").values
