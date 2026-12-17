import logging
import os
import re
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

os.environ.setdefault(
    "WORKSHOP_POLICY_DIR",
    str(Path(__file__).resolve().parent / "policies"),
)

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from campus_helpdesk.cloud_service import stream_cloud_request
from campus_helpdesk.demo import configure_console_encoding
from campus_helpdesk.dynamodb_state import DynamoDBStateStore
from campus_helpdesk.guardrails import GuardrailDoor
from campus_helpdesk.team_state import StateStore

REGION = "us-east-1"
STUDENT_ID_PATTERN = re.compile(r"STU-\d{4}")
app = BedrockAgentCoreApp()
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def runtime_dependencies() -> tuple[StateStore, GuardrailDoor]:
    import boto3

    region = os.getenv("AWS_REGION", REGION)
    if region != REGION:
        raise RuntimeError(f"This workshop runtime is limited to {REGION}.")

    guardrail_arn = os.getenv("GUARDRAIL_ARN")
    guardrail_version = os.getenv("GUARDRAIL_VERSION")
    if not guardrail_arn or not guardrail_version:
        raise RuntimeError("The runtime guardrail configuration is missing.")

    state_store = DynamoDBStateStore(
        boto3.client("dynamodb", region_name=REGION),
        os.getenv("STATE_TABLE_NAME", "CampusHelpdeskState"),
    )
    guardrail = GuardrailDoor(
        boto3.client("bedrock-runtime", region_name=REGION),
        guardrail_arn,
        guardrail_version,
    )
    return state_store, guardrail


@app.entrypoint
def invoke(payload: dict[str, object], context: object) -> Iterator[dict[str, str]]:
    """Streams: each labelled line as the agents print it, then the reply, route and trace (AgentCore sends a
    generator's items to the caller as server-sent events)."""
    configure_console_encoding()
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        yield {"error": "question is required and must be non-empty."}
        return

    student_id = payload.get("student_id", "STU-1047")
    if not isinstance(student_id, str) or not STUDENT_ID_PATTERN.fullmatch(student_id):
        yield {"error": "student_id must match STU-####, such as STU-1047."}
        return

    try:
        state_store, guardrail = runtime_dependencies()
        yield from stream_cloud_request(question, student_id, state_store, guardrail)
    except Exception:
        LOGGER.exception("AgentCore request failed.")
        yield {"error": "The request could not be completed. Check the runtime logs."}


if __name__ == "__main__":
    app.run()
