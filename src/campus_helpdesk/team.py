import json
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent
from strands.tools.executors import SequentialToolExecutor

from campus_helpdesk.config import make_model
from campus_helpdesk.team_state import (
    InMemoryStateStore,
    StateConflictError,
    StateSnapshot,
    StateStore,
)
from campus_helpdesk.tools import search_rulebooks_parallel, student_record_text

MAX_STATE_RETRIES = 3
MAX_WORKER_TOOL_CALLS = 3
MAX_WORKER_CALLS_PER_REQUEST = 8
COLORS = {
    "User": "\033[90m",
    "Orchestrator": "\033[95m",
    "Records": "\033[94m",
    "Policy": "\033[96m",
    "Eligibility": "\033[93m",
    "Communication": "\033[92m",
    "Guardrail": "\033[91m",
}
RESET = "\033[0m"

ORCHESTRATOR_PROMPT = """You are the Orchestrator. Route workers; never answer the student.
A rule-only question needs only Policy, then Communication.
To apply a rule to a student's record, call Records, Policy, Eligibility, then Communication.
For a calculation needing no record or rule, call Communication only.
Call one worker at a time. Communication is always last."""

RECORDS_PROMPT = (
    "You are Records. Look up the student ID in shared state with your tool. "
    "Return the record facts to Orchestrator; do not advise the student."
)
# A tool-using worker that answers without its tool is asked once more (seen once in nine cloud runs on 17 December:
# Records said it had no lookup tool). The evidence key shows whether the tool ran.
TOOL_EVIDENCE = {"Records": ("record_facts", "get_student_record"), "Policy": ("policy_facts", "search_rulebooks")}
POLICY_PROMPT = (
    "You are Policy. Search the rulebooks for the question in shared state. "
    "Return matching rules to Orchestrator; do not interpret or advise."
)
ELIGIBILITY_PROMPT = (
    "You are Eligibility. Apply only the policy_facts to the record_facts in "
    "shared state. Do not add rules or facts. If either is missing or does "
    "not answer the question, say that a decision cannot be made. Return the "
    "decision and reasons to Orchestrator, not to the student."
)
COMMUNICATION_PROMPT = (
    "You are Communication. Use only the question, record_facts, policy_facts, "
    "and eligibility_result supplied in shared state. Do not add facts or "
    "rules from outside it. Use record_facts only when relevant. For a personal "
    "eligibility question without eligibility_result, say it has not been "
    "checked; never decide it yourself. If evidence is missing, say so. Do not "
    "infer dates, deadlines, exceptions, or advice not stated in the supplied "
    "evidence. Write plain text for a terminal: no tables, bold or heading "
    "markers, or emoji; short hyphen lists are fine."
)

PERSONAL_ELIGIBILITY_QUESTION = re.compile(
    r"\b(?:(?:am|would) i|do i)\b.{0,60}"
    r"\b(?:eligible|qualif(?:y|ied)|meet(?:ing)? (?:the )?requirements)\b",
    re.IGNORECASE,
)
THINKING_BLOCK = re.compile(
    r"<thinking\b[^>]*>.*?(?:</thinking\s*>|$)",
    re.IGNORECASE | re.DOTALL,
)
POLICY_FILE_HEADER = re.compile(r"(?m)^([A-Za-z0-9_-]+\.md):[ \t]*$")
COMMUNICATION_CONTEXT_KEYS = (
    "question",
    "record_facts",
    "policy_facts",
    "eligibility_result",
)


@dataclass(frozen=True)
class TeamRunResult:
    reply: str
    worker_calls: tuple[str, ...]
    route: str


def _worker_result_key(worker_name: str) -> str:
    return (
        "communication_result"
        if worker_name == "Communication"
        else f"{worker_name.lower()}_result"
    )


class WorkerToolCallLimit:
    """Stop a tool-using worker after a bounded number of tool calls."""

    def __init__(
        self,
        worker_name: str,
        max_calls: int = MAX_WORKER_TOOL_CALLS,
    ) -> None:
        self.worker_name = worker_name
        self.max_calls = max_calls
        self.calls = 0
        self.reached = False
        self._lock = threading.Lock()

    def _stop(self, event: BeforeToolCallEvent) -> None:
        event.agent.cancel(after_current_tools=True)

    def __call__(self, event: BeforeToolCallEvent) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                event.cancel_tool = (
                    f"{self.worker_name} tool-call limit reached ({self.max_calls})."
                )
                return

            self.calls += 1
            if self.calls == self.max_calls:
                self.reached = True
                emit(
                    self.worker_name,
                    f"Tool-call limit reached ({self.max_calls}); stopping this worker.",
                )
                self._stop(event)


class WorkerRequestController:
    """Bound and serialize worker requests for one orchestrator run."""

    def __init__(
        self,
        state_store: StateStore,
        request_id: str,
        stop_routing: Callable[[], None],
        max_calls: int = MAX_WORKER_CALLS_PER_REQUEST,
    ) -> None:
        self.state_store = state_store
        self.request_id = request_id
        self.stop_routing = stop_routing
        self.max_calls = max_calls
        self.calls = 0
        self._routing_closed = threading.Event()
        self.limit_reached = False
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()

    @property
    def routing_closed(self) -> bool:
        return self._routing_closed.is_set()

    def _close_routing(self) -> None:
        with self._close_lock:
            if self._routing_closed.is_set():
                return
            self._routing_closed.set()
        self.stop_routing()

    def run(self, worker_name: str, run_worker: Callable[[], str]) -> str:
        with self._lock:
            snapshot = self.state_store.read(self.request_id)
            cached = snapshot.values.get(_worker_result_key(worker_name))

            if self._routing_closed.is_set():
                if isinstance(cached, str):
                    emit(
                        "Orchestrator",
                        f"{worker_name} already ran; returning its stored result.",
                    )
                    return cached
                emit("Orchestrator", f"Routing has ended; skipping {worker_name}.")
                return "Routing has ended."

            if self.calls >= self.max_calls:
                self.limit_reached = True
                emit(
                    "Orchestrator",
                    f"Worker-call limit reached ({self.max_calls}); ending routing.",
                )
                self._close_routing()
                return "Worker-call limit reached; routing stopped."

            self.calls += 1

            if worker_name == "Communication":
                emit("Orchestrator", "Communication requested; ending routing.")
                self._close_routing()

            if isinstance(cached, str):
                emit(
                    "Orchestrator",
                    f"{worker_name} already ran; returning its stored result.",
                )
                return cached

            emit("Orchestrator", f"Calling {worker_name}.")
            return run_worker()


def emit(agent_name: str, message: str) -> None:
    color = COLORS[agent_name]
    display_message = str(message).replace("**", "").replace("`", "")
    for line in display_message.splitlines() or [""]:
        print(f"{color}[{agent_name}] {line}{RESET}")


def persist_worker_result(
    state_store: StateStore,
    request_id: str,
    worker_name: str,
    result: str,
    evidence: Mapping[str, str],
) -> StateSnapshot:
    for attempt in range(MAX_STATE_RETRIES + 1):
        snapshot = state_store.read(request_id)
        calls = snapshot.values.get("worker_calls")
        if not isinstance(calls, list) or not all(
            isinstance(call, str) for call in calls
        ):
            raise RuntimeError("Shared state has an invalid worker call history.")

        key = _worker_result_key(worker_name)
        changes: dict[str, object] = {
            key: result,
            "worker_calls": [*calls, worker_name],
        }
        changes.update(evidence)
        try:
            return state_store.update(
                request_id,
                expected_version=snapshot.version,
                changes=changes,
            )
        except StateConflictError:
            if attempt == MAX_STATE_RETRIES:
                raise
            emit(
                worker_name,
                f"State conflict; retrying update ({attempt + 1}/{MAX_STATE_RETRIES}).",
            )
    raise RuntimeError("Worker state update retries were exhausted.")


def route_summary(worker_calls: Sequence[str]) -> str:
    return "Route: " + " -> ".join(("Orchestrator", *worker_calls))


def strip_thinking_blocks(text: str) -> str:
    text = THINKING_BLOCK.sub("", text)
    text = re.sub(r"</?thinking\b[^>]*>", "", text, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def merge_policy_facts(existing: str | None, incoming: str) -> str:
    def rulebooks(text: str) -> list[tuple[str, str]]:
        headers = list(POLICY_FILE_HEADER.finditer(text))
        return [
            (
                header.group(1),
                text[
                    header.end() : headers[index + 1].start()
                    if index + 1 < len(headers)
                    else len(text)
                ].strip(),
            )
            for index, header in enumerate(headers)
        ]

    collected = rulebooks(existing or "")
    new_rulebooks = rulebooks(incoming)
    if not new_rulebooks:
        return existing if collected else incoming.strip()

    merged: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, body in (*collected, *new_rulebooks):
        if name not in seen:
            merged.append((name, body))
            seen.add(name)
    return "\n\n".join(f"{name}:\n{body}" for name, body in merged)


def communication_context(values: Mapping[str, object]) -> dict[str, object]:
    return {key: values[key] for key in COMMUNICATION_CONTEXT_KEYS if key in values}


def communication_fallback(values: Mapping[str, object]) -> str | None:
    question = values.get("question")
    if not isinstance(question, str):
        raise RuntimeError("Shared request state has no question.")
    decision = values.get("eligibility_result")
    if (
        PERSONAL_ELIGIBILITY_QUESTION.search(question)
        and (not isinstance(decision, str) or not decision.strip())
    ):
        return (
            "Eligibility has not been checked yet. I can't give a decision "
            "until the Eligibility worker checks the record against the policy."
        )
    return None


def _agent_text(
    agent: Agent,
    prompt: str,
    tool_call_limit: WorkerToolCallLimit | None = None,
) -> str:
    result = agent(prompt)
    content = result.message.get("content")
    if not isinstance(content, list):
        raise RuntimeError("A worker returned a message without content.")
    text = "\n".join(
        part["text"]
        for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )
    text = strip_thinking_blocks(text)
    if not text:
        if tool_call_limit is not None and tool_call_limit.reached:
            return "Tool-call limit reached; use any evidence already collected."
        raise RuntimeError("A worker returned no text.")
    return text


def run_with_communication_guard(
    state_store: StateStore,
    request_id: str,
    orchestrator_call: Callable[[], object],
    communication_call: Callable[[], str],
) -> tuple[str, tuple[str, ...]]:
    orchestrator_call()
    snapshot = state_store.read(request_id)
    if "communication_result" not in snapshot.values:
        communication_call()
        snapshot = state_store.read(request_id)

    reply = snapshot.values.get("communication_result")
    calls = snapshot.values.get("worker_calls")
    if not isinstance(reply, str):
        raise RuntimeError("Communication did not write a student reply.")
    if not isinstance(calls, list) or not all(isinstance(call, str) for call in calls):
        raise RuntimeError("Shared state has an invalid worker call history.")
    if not calls or calls[-1] != "Communication" or "Communication" in calls[:-1]:
        raise RuntimeError("Communication must be the final worker call.")
    return reply, tuple(calls)


class Orchestrator:
    """Route requests to worker agents; only Communication writes the reply."""

    def __init__(self, state_store: StateStore | None = None) -> None:
        self.state_store = state_store or InMemoryStateStore()
        self.model = make_model()

    def handle(self, question: str, student_id: str = "STU-1047") -> TeamRunResult:
        request_id = uuid.uuid4().hex
        self.state_store.create(
            request_id,
            {"question": question, "student_id": student_id, "worker_calls": []},
        )
        emit("User", f"Question: {question}")
        emit("User", f"Student ID: {student_id}")
        emit("Orchestrator", "Routing only; Communication writes the student reply.")

        orchestrator: Agent | None = None

        def stop_routing() -> None:
            if orchestrator is None:
                raise RuntimeError("The Orchestrator has not been initialized.")
            orchestrator.cancel(after_current_tools=True)

        controller = WorkerRequestController(
            self.state_store,
            request_id,
            stop_routing,
        )
        orchestrator = Agent(
            name="Orchestrator",
            model=self.model,
            system_prompt=ORCHESTRATOR_PROMPT,
            tools=self._worker_tools(request_id, controller),
            tool_executor=SequentialToolExecutor(),
            callback_handler=None,
        )

        def route_workers() -> object:
            if orchestrator is None:
                raise RuntimeError("The Orchestrator has not been initialized.")
            snapshot = self.state_store.read(request_id)
            request = json.dumps(snapshot.values, ensure_ascii=False)
            return orchestrator(f"Route this request:\n{request}")

        reply, worker_calls = run_with_communication_guard(
            self.state_store,
            request_id,
            route_workers,
            lambda: self._run_worker("Communication", request_id),
        )
        route = route_summary(worker_calls)
        emit("Orchestrator", route)
        return TeamRunResult(reply, worker_calls, route)

    def _worker_tools(
        self,
        request_id: str,
        controller: WorkerRequestController,
    ) -> list[object]:
        @tool
        def records_worker() -> str:
            """Ask Records to look up the current student's details."""
            return controller.run(
                "Records",
                lambda: self._run_worker("Records", request_id),
            )

        @tool
        def policy_worker() -> str:
            """Ask Policy to find the relevant college rulebook entries."""
            return controller.run(
                "Policy",
                lambda: self._run_worker("Policy", request_id),
            )

        @tool
        def eligibility_worker() -> str:
            """Ask Eligibility to apply the retrieved rule to the record."""
            def run_eligibility() -> str:
                state = self.state_store.read(request_id)
                missing = [
                    key
                    for key in ("record_facts", "policy_facts")
                    if key not in state.values
                ]
                if missing:
                    message = (
                        f"Cannot apply the rule yet; missing {', '.join(missing)}."
                    )
                    emit("Eligibility", message)
                    return message
                return self._run_worker("Eligibility", request_id)

            return controller.run("Eligibility", run_eligibility)

        @tool
        def communication_worker() -> str:
            """Run Communication now; it writes the final reply and ends routing."""
            return controller.run(
                "Communication",
                lambda: self._run_worker("Communication", request_id),
            )

        return [
            records_worker,
            policy_worker,
            eligibility_worker,
            communication_worker,
        ]

    def _run_worker(
        self,
        worker_name: str,
        request_id: str,
    ) -> str:
        snapshot = self.state_store.read(request_id)
        emit(worker_name, f"Reading shared state version {snapshot.version}.")
        evidence: dict[str, str] = {}
        fallback = (
            communication_fallback(snapshot.values)
            if worker_name == "Communication"
            else None
        )
        if fallback is not None:
            result = fallback
        else:
            tool_call_limit = (
                WorkerToolCallLimit(worker_name)
                if worker_name in ("Records", "Policy")
                else None
            )
            agent = self._make_worker(
                worker_name,
                request_id,
                evidence,
                tool_call_limit,
            )
            values = (
                communication_context(snapshot.values)
                if worker_name == "Communication"
                else snapshot.values
            )
            if worker_name == "Eligibility":
                values = {
                    key: snapshot.values[key]
                    for key in ("question", "record_facts", "policy_facts")
                    if key in snapshot.values
                }
            request = json.dumps(values, ensure_ascii=False)
            result = _agent_text(
                agent,
                f"Shared request state:\n{request}",
                tool_call_limit,
            )
            needed = TOOL_EVIDENCE.get(worker_name)
            if needed and needed[0] not in evidence:
                emit(worker_name, f"Answered without calling {needed[1]}; asking once more.")
                result = _agent_text(
                    agent,
                    f"You did not call {needed[1]}. It is available to you: call it now, "
                    "then answer from its result.",
                    tool_call_limit,
                )

        key = _worker_result_key(worker_name)
        updated = persist_worker_result(
            self.state_store,
            request_id,
            worker_name,
            result,
            evidence,
        )
        emit(worker_name, f"Saved {key} at state version {updated.version}.")
        emit(
            worker_name,
            f"Student reply: {result}" if worker_name == "Communication" else result,
        )
        return result

    def _make_worker(
        self,
        worker_name: str,
        request_id: str,
        evidence: dict[str, str],
        tool_call_limit: WorkerToolCallLimit | None = None,
    ) -> Agent:
        if worker_name == "Records":
            return Agent(
                name="Records",
                model=self.model,
                system_prompt=RECORDS_PROMPT,
                tools=[self._record_tool(request_id, evidence)],
                hooks=[tool_call_limit.__call__] if tool_call_limit is not None else None,
                callback_handler=None,
            )
        if worker_name == "Policy":
            return Agent(
                name="Policy",
                model=self.model,
                system_prompt=POLICY_PROMPT,
                tools=[self._policy_tool(evidence)],
                hooks=[tool_call_limit.__call__] if tool_call_limit is not None else None,
                callback_handler=None,
            )
        if worker_name == "Eligibility":
            return Agent(
                name="Eligibility",
                model=self.model,
                system_prompt=ELIGIBILITY_PROMPT,
                callback_handler=None,
            )
        if worker_name == "Communication":
            return Agent(
                name="Communication",
                model=self.model,
                system_prompt=COMMUNICATION_PROMPT,
                callback_handler=None,
            )
        raise ValueError(f"Unknown worker: {worker_name}")

    def _record_tool(self, request_id: str, evidence: dict[str, str]):
        @tool
        def get_student_record() -> str:
            """Return the current student's name, branch, year, attendance, CGPA, and backlogs."""
            state = self.state_store.read(request_id)
            student_id = state.values.get("student_id")
            if not isinstance(student_id, str):
                raise ValueError("Shared request state has no student ID.")
            emit("Records", f"Tool call: get_student_record({student_id!r})")
            result = student_record_text(student_id)
            evidence["record_facts"] = result
            emit("Records", f"Tool result: {result}")
            return result

        return get_student_record

    @staticmethod
    def _policy_tool(evidence: dict[str, str]):
        @tool
        def search_rulebooks(query: str) -> str:
            """Search placement, academics, and hostel rulebooks in parallel."""
            emit("Policy", f"Tool call: search_rulebooks({query!r})")
            result = search_rulebooks_parallel(query)
            evidence["policy_facts"] = merge_policy_facts(
                evidence.get("policy_facts"),
                result,
            )
            emit("Policy", f"Merged rulebook results:\n{evidence['policy_facts']}")
            return result

        return search_rulebooks
