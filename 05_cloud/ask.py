import argparse
import json
import re
import uuid

from campus_helpdesk import QUESTION
from campus_helpdesk.demo import configure_console_encoding

from aws_resources import REGION, RUNTIME_NAME, aws_client, list_agent_runtimes

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def find_ready_runtime() -> str:
    control = aws_client("bedrock-agentcore-control")
    matches = [
        runtime
        for runtime in list_agent_runtimes(control, RUNTIME_NAME)
        if runtime.get("status") == "READY"
    ]
    if not matches:
        raise RuntimeError(
            f"No READY AgentCore runtime named {RUNTIME_NAME!r} exists in {REGION}."
        )
    runtime = max(matches, key=lambda item: str(item.get("lastUpdatedAt", "")))
    arn = runtime.get("agentRuntimeArn")
    if not isinstance(arn, str):
        raise RuntimeError("The AgentCore runtime response did not include its ARN.")
    return arn


def invoke_runtime(question: str, student_id: str) -> dict[str, str]:
    runtime = aws_client("bedrock-agentcore")
    response = runtime.invoke_agent_runtime(
        agentRuntimeArn=find_ready_runtime(),
        runtimeSessionId=f"workshop-{uuid.uuid4().hex}",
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
    for field in ("reply", "route", "trace"):
        if not isinstance(result.get(field), str):
            raise RuntimeError(f"AgentCore response is missing {field!r}.")
    return result


def main() -> None:
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Ask the deployed campus helpdesk.")
    parser.add_argument("--student-id", default="STU-1047")
    parser.add_argument("--question", default=QUESTION)
    args = parser.parse_args()

    result = invoke_runtime(args.question, args.student_id)
    trace = result["trace"]
    plain_trace = ANSI_ESCAPE.sub("", trace).rstrip()
    route_line = f"[Orchestrator] {result['route']}"
    if not plain_trace.endswith(route_line):
        raise RuntimeError("The runtime trace does not end with its route summary.")
    print(trace, end="" if trace.endswith("\n") else "\n")


if __name__ == "__main__":
    main()
