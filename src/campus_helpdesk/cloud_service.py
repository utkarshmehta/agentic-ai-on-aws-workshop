import queue
import re
import threading
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import sys
from typing import Callable, Iterator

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

    trace = _user_lines(output.getvalue())
    display_output = TeeOutput(sys.stdout)
    with redirect_stdout(display_output):
        _emit("Guardrail", f"Output blocked: {output_decision.message}")
        _emit("Orchestrator", result.route)
    return CloudRequestResult(
        output_decision.message,
        result.route,
        trace.getvalue() + display_output.getvalue(),
    )


class _LineQueue:
    """A stdout that passes everything on (so the runtime's log keeps every line) and queues each whole line."""

    def __init__(self, lines: "queue.Queue[str | None]", stream):
        self.lines, self.stream = lines, stream
        self.partial = ""
        self.lock = threading.Lock()

    def write(self, text: str) -> int:
        self.stream.write(text)
        with self.lock:
            self.partial += text
            *whole, self.partial = self.partial.split("\n")
            for line in whole:
                self.lines.put(line)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def close(self) -> None:
        with self.lock:
            if self.partial:
                self.lines.put(self.partial)
                self.partial = ""
        self.lines.put(None)


def stream_cloud_request(
    question: str,
    student_id: str,
    state_store: StateStore,
    guardrail: GuardrailDoor,
    run_team: Callable[[StateStore, str, str], TeamRunResult] | None = None,
) -> Iterator[dict[str, str]]:
    """handle_cloud_request, with each labelled line sent as soon as an agent prints it: {"line": ...} events,
    then the same reply, route and trace as before.

    Communication's lines, and everything after them, are held back until the output guardrail has checked the
    reply: they are sent from the final trace, so a blocked reply is never shown, as before."""
    lines: "queue.Queue[str | None]" = queue.Queue()
    writer = _LineQueue(lines, sys.stdout)
    outcome: dict[str, object] = {}

    def work() -> None:
        try:
            with redirect_stdout(writer):
                outcome["result"] = handle_cloud_request(
                    question, student_id, state_store, guardrail, run_team
                )
        except Exception as error:  # raised again below, in the caller's thread
            outcome["error"] = error
        finally:
            writer.close()

    threading.Thread(target=work, daemon=True).start()
    shown: list[str] = []
    holding = False
    while (line := lines.get()) is not None:
        plain = ANSI_ESCAPE.sub("", line).strip()
        holding = holding or plain.startswith("[Communication]")
        if not holding:
            shown.append(plain)
            yield {"line": line}
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    result: CloudRequestResult = outcome["result"]  # type: ignore[assignment]
    for line in _not_yet_sent(shown, result.trace):
        yield {"line": line}
    yield {"reply": result.reply, "route": result.route, "trace": result.trace}


def _not_yet_sent(shown: list[str], trace: str) -> list[str]:
    """The trace's lines after the last one already sent. A blocked reply's trace leaves out the team's lines,
    so those are skipped over rather than matched."""
    lines = trace.splitlines()
    plain = [ANSI_ESCAPE.sub("", line).strip() for line in lines]
    rest = 0
    for seen in shown:
        if seen in plain[rest:]:
            rest = plain.index(seen, rest) + 1
    return lines[rest:]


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


def _user_lines(trace: str) -> StringIO:
    filtered = StringIO()
    for line in trace.splitlines():
        plain = ANSI_ESCAPE.sub("", line)
        if "[User]" in plain:
            filtered.write(f"{line}\n")
    return filtered


def _emit(agent_name: str, message: str) -> None:
    color = COLORS[agent_name]
    for line in message.splitlines() or [""]:
        print(f"{color}[{agent_name}] {line}{RESET}")
