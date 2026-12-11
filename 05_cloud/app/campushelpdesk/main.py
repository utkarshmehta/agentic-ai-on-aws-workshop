import os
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
from campus_helpdesk import QUESTION

REGION = "us-east-1"
app = BedrockAgentCoreApp()


@lru_cache(maxsize=1)
def runtime_dependencies() -> tuple[StateStore, GuardrailDoor]:
    import boto3

    region = os.getenv("AWS_REGION", REGION)
    if region != REGION:
        raise RuntimeError(f"This workshop runtime is limited to {REGION}.")

    cloudformation = boto3.client("cloudformation", region_name=REGION)
    stack_name = os.getenv("FOUNDATION_STACK_NAME", "CampusHelpdeskFoundation")
    stacks = cloudformation.describe_stacks(StackName=stack_name)["Stacks"]
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stacks[0]["Outputs"]}

    state_store = DynamoDBStateStore(
        boto3.client("dynamodb", region_name=REGION),
        os.getenv("STATE_TABLE_NAME", "CampusHelpdeskState"),
    )
    guardrail = GuardrailDoor(
        boto3.client("bedrock-runtime", region_name=REGION),
        outputs["GuardrailId"],
        outputs["GuardrailVersion"],
    )
    return state_store, guardrail


@app.entrypoint
def invoke(payload: dict[str, object], context: object) -> dict[str, str]:
    configure_console_encoding()
    question = payload.get("question", QUESTION)
    student_id = payload.get("student_id", "STU-1047")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(student_id, str) or not student_id.strip():
        raise ValueError("student_id must be a non-empty string.")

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


if __name__ == "__main__":
    app.run()
