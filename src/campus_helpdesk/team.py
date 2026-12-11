import json
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from strands import Agent, tool

from campus_helpdesk.config import make_model
from campus_helpdesk.team_state import (
    InMemoryStateStore,
    StateConflictError,
    StateSnapshot,
    StateStore,
)
from campus_helpdesk.tools import search_rulebooks_parallel, student_record_text

MAX_STATE_RETRIES = 3
COLORS = {
    "User": "\033[90m",
    "Orchestrator": "\033[95m",
    "Records": "\033[94m",
    "Policy": "\033[96m",
    "Eligibility": "\033[93m",
    "Communication": "\033[92m",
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
    "checked; never decide it yourself. If evidence is missing, say so."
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


def emit(agent_name: str, message: str) -> None:
    color = COLORS[agent_name]
    for line in str(message).splitlines() or [""]:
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

        key = (
            "communication_result"
            if worker_name == "Communication"
            else f"{worker_name.lower()}_result"
        )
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


def _agent_text(agent: Agent, prompt: str) -> str:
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

        snapshot = self.state_store.read(request_id)
        orchestrator = Agent(
            model=self.model,
            system_prompt=ORCHESTRATOR_PROMPT,
            tools=self._worker_tools(request_id),
            callback_handler=None,
        )

        def route_workers() -> object:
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

    def _worker_tools(self, request_id: str) -> list[object]:
        @tool
        def records_worker() -> str:
            """Ask Records to look up the current student's details."""
            emit("Orchestrator", "Calling Records.")
            return self._run_worker("Records", request_id)

        @tool
        def policy_worker() -> str:
            """Ask Policy to find the relevant college rulebook entries."""
            emit("Orchestrator", "Calling Policy.")
            return self._run_worker("Policy", request_id)

        @tool
        def eligibility_worker() -> str:
            """Ask Eligibility to apply the retrieved rule to the record."""
            state = self.state_store.read(request_id)
            missing = [
                key
                for key in ("record_facts", "policy_facts")
                if key not in state.values
            ]
            if missing:
                message = f"Cannot apply the rule yet; missing {', '.join(missing)}."
                emit("Eligibility", message)
                return message
            emit("Orchestrator", "Calling Eligibility.")
            return self._run_worker("Eligibility", request_id)

        @tool
        def communication_worker() -> str:
            """Request the final reply; Communication runs after routing ends."""
            emit("Orchestrator", "Communication requested; it will run last.")
            return "Communication is deferred until the Orchestrator finishes routing."

        return [
            records_worker,
            policy_worker,
            eligibility_worker,
            communication_worker,
        ]

    def _run_worker(self, worker_name: str, request_id: str) -> str:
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
            agent = self._make_worker(worker_name, request_id, evidence)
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
            result = _agent_text(agent, f"Shared request state:\n{request}")

        key = (
            "communication_result"
            if worker_name == "Communication"
            else f"{worker_name.lower()}_result"
        )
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
        self, worker_name: str, request_id: str, evidence: dict[str, str]
    ) -> Agent:
        if worker_name == "Records":
            return Agent(
                model=self.model,
                system_prompt=RECORDS_PROMPT,
                tools=[self._record_tool(request_id, evidence)],
                callback_handler=None,
            )
        if worker_name == "Policy":
            return Agent(
                model=self.model,
                system_prompt=POLICY_PROMPT,
                tools=[self._policy_tool(evidence)],
                callback_handler=None,
            )
        if worker_name == "Eligibility":
            return Agent(
                model=self.model,
                system_prompt=ELIGIBILITY_PROMPT,
                callback_handler=None,
            )
        if worker_name == "Communication":
            return Agent(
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
            evidence["policy_facts"] = result
            emit("Policy", f"Merged rulebook results:\n{result}")
            return result

        return search_rulebooks
