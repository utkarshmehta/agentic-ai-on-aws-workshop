import re
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import sys
from typing import Callable

from campus_helpdesk.guardrails import GuardrailDoor
from campus_helpdesk.team import COLORS, RESET, Orchestrator, TeamRunResult
from campus_helpdesk.team_state import StateStore

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


class TeeOutput:
    def __init__(self, stream):
        self.stream = stream
        self.captured = StringIO()

    def write(self, text: str) -> int:
        self.captured.write(text)
        self.stream.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def getvalue(self) -> str:
        return self.captured.getvalue()


@dataclass(frozen=True)
class CloudRequestResult:
    reply: str
    route: str
    trace: str


def handle_cloud_request(
    question: str,
    student_id: str,
    state_store: StateStore,
    guardrail: GuardrailDoor,
    run_team: Callable[[StateStore, str, str], TeamRunResult] | None = None,
) -> CloudRequestResult:
    input_decision = guardrail.check("INPUT", question)
    if not input_decision.allowed:
        return _input_blocked(question, student_id, input_decision.message)

    run_team = run_team or _run_team
    output = TeeOutput(sys.stdout)
    with redirect_stdout(output):
        result = run_team(state_store, question, student_id)

    output_decision = guardrail.check("OUTPUT", result.reply)
    if output_decision.allowed:
        return CloudRequestResult(result.reply, result.route, output.getvalue())

    trace = _hide_student_reply(output.getvalue())
    display_output = TeeOutput(sys.stdout)
    with redirect_stdout(display_output):
        _emit("Guardrail", f"Output blocked: {output_decision.message}")
        _emit("Orchestrator", result.route)
    return CloudRequestResult(
        output_decision.message,
        result.route,
        trace.getvalue() + display_output.getvalue(),
    )


def _run_team(
    state_store: StateStore,
    question: str,
    student_id: str,
) -> TeamRunResult:
    return Orchestrator(state_store).handle(question, student_id)


def _input_blocked(question: str, student_id: str, message: str) -> CloudRequestResult:
    output = TeeOutput(sys.stdout)
    with redirect_stdout(output):
        _emit("User", f"Question: {question}")
        _emit("User", f"Student ID: {student_id}")
        _emit("Guardrail", f"Input blocked: {message}")
        _emit("Orchestrator", "Route: Guardrail")
    return CloudRequestResult(message, "Route: Guardrail", output.getvalue())


def _hide_student_reply(trace: str) -> StringIO:
    filtered = StringIO()
    skipping_reply = False
    for line in trace.splitlines():
        plain = ANSI_ESCAPE.sub("", line)
        if "[Communication] Student reply:" in plain:
            skipping_reply = True
            continue
        if skipping_reply and "[Communication]" in plain:
            continue
        skipping_reply = False
        if "[Orchestrator] Route:" in plain:
            continue
        filtered.write(f"{line}\n")
    return filtered


def _emit(agent_name: str, message: str) -> None:
    color = COLORS[agent_name]
    for line in message.splitlines() or [""]:
        print(f"{color}[{agent_name}] {line}{RESET}")
