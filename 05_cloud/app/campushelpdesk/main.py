import logging
import os
import re
from functools import lru_cache
from pathlib import Path

os.environ.setdefault(
    "WORKSHOP_POLICY_DIR",
    str(Path(__file__).resolve().parent / "policies"),
)

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from campus_helpdesk.cloud_service import CloudRequestResult, handle_cloud_request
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
def invoke(payload: dict[str, object], context: object) -> dict[str, str]:
    configure_console_encoding()
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        return {"error": "question is required and must be non-empty."}

    student_id = payload.get("student_id", "STU-1047")
    if not isinstance(student_id, str) or not STUDENT_ID_PATTERN.fullmatch(student_id):
        return {"error": "student_id must match STU-####, such as STU-1047."}

    try:
        state_store, guardrail = runtime_dependencies()
        result: CloudRequestResult = handle_cloud_request(
            question,
            student_id,
            state_store,
            guardrail,
        )
        return {
            "reply": result.reply,
            "route": result.route,
            "trace": result.trace,
        }
    except Exception:
        LOGGER.exception("AgentCore request failed.")
        return {
            "error": "The request could not be completed. Check the runtime logs."
        }


if __name__ == "__main__":
    app.run()
