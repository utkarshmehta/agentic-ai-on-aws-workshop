import json
import os
import sys
from pathlib import Path

from aws_resources import (
    FOUNDATION_STACK_NAME,
    REGION,
    STATE_TABLE_NAME,
    run_agentcore,
    run_aws,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CLI_PROJECT = PROJECT_ROOT
RUNTIME_SOURCE = PROJECT_ROOT / "app" / "campushelpdesk"
REPOSITORY_ROOT = PROJECT_ROOT.parent


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")


def stage_runtime_files() -> None:
    import shutil

    shutil.copytree(
        REPOSITORY_ROOT / "src" / "campus_helpdesk",
        RUNTIME_SOURCE / "campus_helpdesk",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        REPOSITORY_ROOT / "policies",
        RUNTIME_SOURCE / "policies",
        dirs_exist_ok=True,
    )
    print("Staged shared Python package and fictional rulebooks for CodeZip.")


def foundation_outputs() -> dict[str, str]:
    response = run_aws(
        [
            "cloudformation",
            "describe-stacks",
            "--stack-name",
            FOUNDATION_STACK_NAME,
            "--region",
            REGION,
            "--output",
            "json",
        ],
        capture_output=True,
    )
    stacks = json.loads(response.stdout)["Stacks"]
    return {item["OutputKey"]: item["OutputValue"] for item in stacks[0]["Outputs"]}


def model_profile_parts(model_profile_id: str) -> tuple[str, str]:
    if not model_profile_id.startswith("us.") or len(model_profile_id) <= 3:
        raise ValueError(
            "BEDROCK_MODEL_ID must be a US inference profile, such as "
            "'us.amazon.ergo-1.0'."
        )
    return model_profile_id, model_profile_id[3:]


def deploy_foundation(model_profile_id: str, foundation_model_id: str) -> None:
    run_aws(
        [
            "cloudformation",
            "deploy",
            "--template-file",
            str(PROJECT_ROOT / "template.yaml"),
            "--stack-name",
            FOUNDATION_STACK_NAME,
            "--region",
            REGION,
            "--capabilities",
            "CAPABILITY_NAMED_IAM",
            "--parameter-overrides",
            f"ModelProfileId={model_profile_id}",
            f"FoundationModelId={foundation_model_id}",
        ]
    )


def deploy_runtime(role_arn: str, model_profile_id: str) -> None:
    project_file = PROJECT_ROOT / "agentcore" / "agentcore.json"
    original = project_file.read_bytes()
    try:
        project = json.loads(original)
        runtime = next(
            item
            for item in project["runtimes"]
            if item["name"] == "campushelpdesk"
        )
        runtime["executionRoleArn"] = role_arn
        runtime["envVars"] = [
            {"name": name, "value": value}
            for name, value in {
                "BEDROCK_MODEL_ID": model_profile_id,
                "FOUNDATION_STACK_NAME": FOUNDATION_STACK_NAME,
                "STATE_TABLE_NAME": STATE_TABLE_NAME,
            }.items()
        ]
        project_file.write_text(
            json.dumps(project, indent=2) + "\n",
            encoding="utf-8",
        )
        run_agentcore(["deploy", "--region", REGION], CLI_PROJECT)
    finally:
        project_file.write_bytes(original)


def main() -> None:
    configure_console_encoding()
    if os.getenv("AWS_PROFILE") is None and not os.getenv("AWS_ACCESS_KEY_ID"):
        print(
            "Using the standard AWS credential chain. Check the active account "
            "with `aws sts get-caller-identity` before continuing."
        )
    run_aws(["sts", "get-caller-identity", "--region", REGION])
    model_profile_id, foundation_model_id = model_profile_parts(
        os.getenv("BEDROCK_MODEL_ID", "us.amazon.ergo-1.0")
    )
    stage_runtime_files()
    deploy_foundation(model_profile_id, foundation_model_id)
    outputs = foundation_outputs()
    deploy_runtime(outputs["RuntimeRoleArn"], model_profile_id)
    print(f"Deployment finished in {REGION}.")
    print("The account-level CDKToolkit and Transaction Search settings are shared resources.")
    print("Remove the demo resources with: uv run python 05_cloud/cleanup.py")


if __name__ == "__main__":
    main()
