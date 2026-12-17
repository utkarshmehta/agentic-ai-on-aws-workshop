import argparse
import json
import re
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from campus_helpdesk import QUESTION
from campus_helpdesk.demo import configure_console_encoding
from botocore.config import Config
from botocore.exceptions import ClientError

from aws_resources import (
    AGENTCORE_STACK_NAME,
    REGION,
    RUNTIME_NAME,
    aws_client,
    list_agent_runtimes,
)

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
STUDENT_ID = re.compile(r"STU-\d{4}")
GREY, RESET = "\033[90m", "\033[0m"
PROJECT_ROOT = Path(__file__).resolve().parent
DEPLOYED_STATE_PATH = PROJECT_ROOT / "agentcore" / ".cli" / "deployed-state.json"
SESSION_ID_PATH = PROJECT_ROOT / ".runtime-session-id"
RUNTIME_CALL_CONFIG = Config(read_timeout=300, retries={"total_max_attempts": 1})


def runtime_arn_from_state(state_path: Path = DEPLOYED_STATE_PATH) -> str | None:
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    targets = state.get("targets", {})
    if not isinstance(targets, dict):
        return None
    for target in targets.values():
        if not isinstance(target, dict):
            continue
        resources = target.get("resources", {})
        runtimes = resources.get("runtimes", {}) if isinstance(resources, dict) else {}
        if not isinstance(runtimes, dict):
            continue
        for runtime in runtimes.values():
            if isinstance(runtime, dict):
                arn = runtime.get("runtimeArn") or runtime.get("agentRuntimeArn")
                if isinstance(arn, str) and arn:
                    return arn
    return None


def ready_runtime_arn(control, runtime_id: str) -> str | None:
    runtime = control.get_agent_runtime(agentRuntimeId=runtime_id)
    if runtime.get("status") != "READY":
        return None
    arn = runtime.get("agentRuntimeArn")
    return arn if isinstance(arn, str) else None


def runtime_arn_from_stack(control, cloudformation) -> str | None:
    try:
        resources = cloudformation.list_stack_resources(
            StackName=AGENTCORE_STACK_NAME
        ).get("StackResourceSummaries", [])
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {
            "ValidationError",
            "ResourceNotFoundException",
        }:
            return None
        raise
    for resource in resources:
        if resource.get("ResourceType") == "AWS::BedrockAgentCore::Runtime":
            runtime_id = resource.get("PhysicalResourceId")
            if isinstance(runtime_id, str) and runtime_id:
                arn = ready_runtime_arn(control, runtime_id)
                if arn:
                    return arn
    return None


def find_ready_runtime() -> str:
    control = aws_client("bedrock-agentcore-control")
    state_arn = runtime_arn_from_state()
    if state_arn:
        state_id = state_arn.rsplit("/", 1)[-1]
        arn = ready_runtime_arn(control, state_id)
        if arn:
            return arn

    cloudformation = aws_client("cloudformation")
    arn = runtime_arn_from_stack(control, cloudformation)
    if arn:
        return arn

    matches = [
        runtime
        for runtime in list_agent_runtimes(control, RUNTIME_NAME)
        if runtime.get("status") == "READY"
    ]
    if not matches:
        raise RuntimeError(
            f"No READY AgentCore runtime was found in {REGION}."
        )
    runtime = max(matches, key=lambda item: str(item.get("lastUpdatedAt", "")))
    arn = runtime.get("agentRuntimeArn")
    if not isinstance(arn, str):
        raise RuntimeError("The AgentCore runtime response did not include its ARN.")
    return arn


def runtime_session_id(
    start_new: bool = False,
    path: Path | None = None,
) -> str:
    path = path or SESSION_ID_PATH
    if not start_new and path.exists():
        session_id = path.read_text(encoding="utf-8").strip()
        if session_id:
            return session_id
    session_id = f"workshop-{uuid.uuid4().hex}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{session_id}\n", encoding="utf-8")
    return session_id


def invoke_runtime(
    question: str,
    student_id: str,
    start_new_session: bool = False,
) -> dict[str, str]:
    runtime = aws_client("bedrock-agentcore", config=RUNTIME_CALL_CONFIG)
    response = runtime.invoke_agent_runtime(
        agentRuntimeArn=find_ready_runtime(),
        runtimeSessionId=runtime_session_id(start_new_session),
        payload=json.dumps(
            {"question": question, "student_id": student_id},
            ensure_ascii=False,
        ).encode("utf-8"),
    )
    status_code = response.get("statusCode")
    if status_code != 200:
        raise RuntimeError(f"AgentCore returned HTTP status {status_code}.")
    body = response["response"].read()
    result = json.loads(body)
    if not isinstance(result, dict):
        raise RuntimeError("AgentCore returned an invalid response.")
    if isinstance(result.get("error"), str):
        return result
    for field in ("reply", "route", "trace"):
        if not isinstance(result.get(field), str):
            raise RuntimeError(f"AgentCore response is missing {field!r}.")
    return result


def say(line: str) -> None:
    print(f"{GREY}{line}{RESET}", flush=True)


@contextmanager
def waiting():
    """While the team works in the cloud, a line that counts the seconds, so the room sees it is working. Only in
    a terminal; it is wiped before the answer is printed."""
    if not sys.stdout.isatty():
        yield
        return
    start = time.monotonic()
    done = threading.Event()

    def tick() -> None:
        while not done.wait(1.0):
            seconds = int(time.monotonic() - start)
            print(f"\r{GREY}[Cloud] Waiting for the team in the cloud: {seconds} s{RESET}", end="", flush=True)

    ticker = threading.Thread(target=tick, daemon=True)
    ticker.start()
    try:
        yield
    finally:
        done.set()
        ticker.join()
        print("\r" + " " * 60 + "\r", end="", flush=True)
        say(f"[Cloud] The team answered in {int(time.monotonic() - start)} s.")


def ask_once(question: str, student_id: str, new_session: bool = False) -> int:
    try:
        with waiting():
            result = invoke_runtime(question, student_id, new_session)
        error = result.get("error")
        if error:
            print(f"[Runtime] Error: {error}")
            return 1
        trace = result["trace"]
        plain_trace = ANSI_ESCAPE.sub("", trace).rstrip()
        route_line = f"[Orchestrator] {result['route']}"
        if not plain_trace.endswith(route_line):
            raise RuntimeError("The runtime trace does not end with its route summary.")
        print(trace, end="" if trace.endswith("\n") else "\n")
        return 0
    except Exception as error:
        message = str(error).strip() or "Runtime request failed."
        print(f"[Runtime] Error: {message}")
        return 1


def chat(student_id: str, new_session: bool = False) -> int:
    """Type a student ID and a question, as many times as you like; an empty question ends it."""
    say("[Cloud] Chat with the team in the cloud. Enter an empty question to finish.")
    failed = 0
    while True:
        say(f"[User] Student ID (Enter for {student_id}):")
        try:
            typed = input().strip().upper()
            if typed and not STUDENT_ID.fullmatch(typed):
                say("[User] Student IDs look like STU-1047. Try again.")
                continue
            student_id = typed or student_id
            say("[User] Your question:")
            question = input().strip()
        except EOFError:
            break
        if not question:
            break
        failed += ask_once(question, student_id, new_session)
        new_session = False
    return 1 if failed else 0


def main() -> int:
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Ask the deployed campus helpdesk.")
    parser.add_argument("--student-id", default="STU-1047")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument(
        "--chat",
        action="store_true",
        help="type a student ID and a question each time, until an empty question",
    )
    parser.add_argument(
        "--new-session",
        action="store_true",
        help="start a new AgentCore session instead of reusing the saved one",
    )
    args = parser.parse_args()
    if args.chat:
        return chat(args.student_id.upper(), args.new_session)
    return ask_once(args.question, args.student_id, args.new_session)


if __name__ == "__main__":
    raise SystemExit(main())
