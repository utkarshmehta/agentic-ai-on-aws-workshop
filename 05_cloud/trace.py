import argparse
import json
import re
import sys
import time
from typing import Any

from botocore.exceptions import ClientError

from ask import find_ready_runtime
from aws_resources import aws_client
from campus_helpdesk.demo import configure_console_encoding
from campus_helpdesk.team import COLORS, RESET

RUNTIME_LOG_GROUP_PREFIX = "/aws/bedrock-agentcore/runtimes/"
XRAY_TRACE_ID = re.compile(r"\b1-[0-9a-f]{8}-[0-9a-f]{24}\b", re.IGNORECASE)
MODEL_OPERATIONS = {
    "chat",
    "completion",
    "generate_content",
    "invoke_model",
    "invoke_model_with_response_stream",
    "text_completion",
}


def runtime_log_group(runtime_arn: str) -> str:
    runtime_id = runtime_arn.rsplit("/", 1)[-1]
    if not runtime_id:
        raise ValueError("The AgentCore runtime ARN has no runtime ID.")
    return f"{RUNTIME_LOG_GROUP_PREFIX}{runtime_id}-DEFAULT"


def normalize_trace_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    xray_match = XRAY_TRACE_ID.search(value)
    if xray_match:
        return xray_match.group(0)
    compact = value.lower()
    if len(compact) == 32 and re.fullmatch(r"[0-9a-f]{32}", compact):
        if compact != "0" * 32:
            return f"1-{compact[:8]}-{compact[8:]}"
    return None


def trace_ids_in_value(value: object) -> set[str]:
    trace_ids: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).casefold() in {"traceid", "trace_id"}:
                trace_id = normalize_trace_id(child)
                if trace_id:
                    trace_ids.add(trace_id)
            trace_ids.update(trace_ids_in_value(child))
    elif isinstance(value, list):
        for child in value:
            trace_ids.update(trace_ids_in_value(child))
    elif isinstance(value, str):
        trace_ids.update(XRAY_TRACE_ID.findall(value))
    return trace_ids


def latest_trace_id(logs, log_group: str) -> str:
    response = logs.describe_log_streams(
        logGroupName=log_group,
        orderBy="LastEventTime",
        descending=True,
        limit=50,
    )
    streams = [
        stream["logStreamName"]
        for stream in response.get("logStreams", [])
        if isinstance(stream.get("logStreamName"), str)
        and stream["logStreamName"].startswith("spans")
    ]
    if not streams:
        raise RuntimeError(
            f"No spans log stream was found in {log_group}; "
            "check AgentCore observability for this runtime."
        )

    candidates: list[tuple[int, str]] = []
    for stream_name in streams:
        events = logs.get_log_events(
            logGroupName=log_group,
            logStreamName=stream_name,
            startFromHead=False,
            limit=10000,
        ).get("events", [])
        for event in events:
            message = event.get("message", "")
            try:
                parsed = json.loads(message)
            except (TypeError, json.JSONDecodeError):
                parsed = message
            for trace_id in trace_ids_in_value(parsed):
                candidates.append((int(event.get("timestamp", 0)), trace_id))
    if not candidates:
        raise RuntimeError(
            f"No trace ID was found in the spans stream in {log_group}."
        )
    return max(candidates)[1]


def fetch_trace(xray, trace_id: str, wait_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + wait_seconds
    while True:
        response = xray.batch_get_traces(TraceIds=[trace_id])
        traces = response.get("Traces", [])
        if traces:
            return traces[0]
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"X-Ray has not made trace {trace_id} available yet."
            )
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def span_nodes(trace: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    nodes: dict[str, dict[str, Any]] = {}
    sequence = 0

    def add_document(document: object, parent_hint: str | None = None) -> None:
        nonlocal sequence
        if not isinstance(document, dict):
            return
        span_id = document.get("id")
        if not isinstance(span_id, str) or not span_id:
            span_id = f"span-{sequence}"
            sequence += 1
        parent_id = document.get("parent_id")
        if not isinstance(parent_id, str) or not parent_id:
            parent_id = parent_hint
        node = nodes.setdefault(
            span_id,
            {
                "id": span_id,
                "name": str(document.get("name", "unnamed span")),
                "parent_id": parent_id,
                "start_time": _number(document.get("start_time")),
                "end_time": _number(document.get("end_time")),
                "metadata": document.get("metadata", {}),
                "children": [],
            },
        )
        if node["parent_id"] is None:
            node["parent_id"] = parent_id
        for child in document.get("subsegments", []):
            add_document(child, span_id)

    for segment in trace.get("Segments", []):
        if not isinstance(segment, dict):
            continue
        document = segment.get("Document", segment)
        if isinstance(document, str):
            try:
                document = json.loads(document)
            except json.JSONDecodeError as error:
                raise ValueError("X-Ray returned an invalid segment document.") from error
        add_document(document)

    roots: list[str] = []
    for span_id, node in nodes.items():
        parent_id = node["parent_id"]
        if isinstance(parent_id, str) and parent_id in nodes:
            nodes[parent_id]["children"].append(span_id)
        else:
            roots.append(span_id)
    for node in nodes.values():
        node["children"].sort(
            key=lambda child_id: (
                nodes[child_id]["start_time"] is None,
                nodes[child_id]["start_time"] or 0,
            )
        )
    roots.sort(
        key=lambda span_id: (
            nodes[span_id]["start_time"] is None,
            nodes[span_id]["start_time"] or 0,
        )
    )
    return nodes, roots


def _nested_values(value: object):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key).casefold(), child
            yield from _nested_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nested_values(child)


def span_kind(node: dict[str, Any]) -> str | None:
    name = str(node.get("name", ""))
    lowered = name.casefold()
    if lowered.startswith("invoke_agent"):
        return "agent"
    if lowered.startswith("execute_tool"):
        return "tool"
    if lowered in MODEL_OPERATIONS:
        return "model"
    for key, value in _nested_values(node.get("metadata", {})):
        if key in {
            "gen_ai.operation.name",
            "llm.request.type",
        } and isinstance(value, str) and value.casefold() in MODEL_OPERATIONS:
            return "model"
    return None


def _worker_for_span(name: str, inherited: str | None) -> str | None:
    match = re.match(r"^invoke_agent[\s/:]+([A-Za-z][A-Za-z0-9_-]*)", name)
    if match and match.group(1) in COLORS:
        return match.group(1)
    return inherited


def _duration(node: dict[str, Any]) -> float | None:
    start = node.get("start_time")
    end = node.get("end_time")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return max(0.0, end - start)
    return None


def render_trace(trace: dict[str, Any], trace_id: str) -> str:
    nodes, roots = span_nodes(trace)
    lines = [f"Trace ID: {trace_id}"]
    if trace.get("IsPartial"):
        lines.append("Partial trace: showing the spans received so far.")
    else:
        lines.append("Trace status: complete.")

    displayed: list[tuple[float, str, str | None]] = []

    def visit(span_id: str, depth: int, owner: str | None) -> None:
        node = nodes[span_id]
        name = str(node["name"])
        kind = span_kind(node)
        current_owner = _worker_for_span(name, owner) if kind == "agent" else owner
        if kind:
            duration = _duration(node)
            label = f"[{current_owner}] " if current_owner in COLORS else ""
            timing = f"{duration:.2f}s" if duration is not None else "duration unavailable"
            color = COLORS.get(current_owner, "")
            reset = RESET if color else ""
            lines.append(f"{'  ' * (depth + 1)}{color}{label}{name} ({timing}){reset}")
            if duration is not None:
                displayed.append((duration, name, current_owner))
            depth += 1
        for child_id in node["children"]:
            visit(child_id, depth, current_owner)

    for root_id in roots:
        visit(root_id, 0, None)

    if displayed:
        duration, name, owner = max(displayed, key=lambda item: item[0])
        label = f"[{owner}] " if owner in COLORS else ""
        lines.append(f"Slowest step: {label}{name} ({duration:.2f}s)")
    else:
        lines.append("Slowest step: unavailable (no timed agent, tool, or model spans).")
    return "\n".join(lines) + "\n"


def main() -> int:
    configure_console_encoding()
    parser = argparse.ArgumentParser(
        description="Print the latest AgentCore request trace or a selected X-Ray trace."
    )
    parser.add_argument(
        "--trace-id",
        help="X-Ray trace ID; by default the newest ID is read from the runtime spans stream",
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=30,
        help="maximum time to wait for X-Ray to return a trace (default: 30)",
    )
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be zero or greater.")

    try:
        if args.trace_id:
            trace_id = normalize_trace_id(args.trace_id)
            if not trace_id:
                raise ValueError("The supplied trace ID is not a valid X-Ray trace ID.")
        else:
            runtime_arn = find_ready_runtime()
            log_group = runtime_log_group(runtime_arn)
            trace_id = latest_trace_id(aws_client("logs"), log_group)
            print(f"Runtime spans: {log_group}/spans")

        trace = fetch_trace(
            aws_client("xray"),
            trace_id,
            args.wait_seconds,
        )
        print(render_trace(trace, trace_id), end="")
        return 0
    except (ClientError, OSError, RuntimeError, ValueError) as error:
        print(f"[Trace] Error: {str(error).strip() or 'Could not fetch the trace.'}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
