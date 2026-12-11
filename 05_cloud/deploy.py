import json
import os
import sys
import time
from pathlib import Path

from botocore.exceptions import ClientError

from aws_resources import (
    FOUNDATION_STACK_NAME,
    REGION,
    STATE_TABLE_NAME,
    aws_client,
    run_agentcore,
    run_aws,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CLI_PROJECT = PROJECT_ROOT
RUNTIME_SOURCE = PROJECT_ROOT / "app" / "campushelpdesk"
REPOSITORY_ROOT = PROJECT_ROOT.parent
TRANSACTION_SEARCH_POLICY_NAME = "CampusHelpdeskTransactionSearch"
TRANSACTION_SEARCH_SPAN_LOG_GROUP = "aws/spans"
APPLICATION_SIGNALS_LOG_GROUP = "/aws/application-signals/data"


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


def ensure_transaction_search() -> None:
    account_id = aws_client("sts").get_caller_identity()["Account"]
    logs = aws_client("logs")
    xray = aws_client("xray")
    application_groups = logs.describe_log_groups(
        logGroupNamePrefix=APPLICATION_SIGNALS_LOG_GROUP
    ).get("logGroups", [])
    if not any(
        group.get("logGroupName") == APPLICATION_SIGNALS_LOG_GROUP
        for group in application_groups
    ):
        try:
            logs.create_log_group(logGroupName=APPLICATION_SIGNALS_LOG_GROUP)
            print("Transaction Search: created the Application Signals log group.")
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "ResourceAlreadyExistsException":
                raise

    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "AllowXRayToWriteSpans",
                "Effect": "Allow",
                "Principal": {"Service": "xray.amazonaws.com"},
                "Action": "logs:PutLogEvents",
                "Resource": [
                    f"arn:aws:logs:{REGION}:{account_id}:"
                    f"log-group:{TRANSACTION_SEARCH_SPAN_LOG_GROUP}:*",
                    f"arn:aws:logs:{REGION}:{account_id}:"
                    f"log-group:{APPLICATION_SIGNALS_LOG_GROUP}:*",
                ],
                "Condition": {
                    "ArnLike": {
                        "aws:SourceArn": f"arn:aws:xray:{REGION}:{account_id}:*"
                    },
                    "StringEquals": {"aws:SourceAccount": account_id},
                },
            }
        ],
    }
    policies = []
    next_token = None
    while True:
        request = {"nextToken": next_token} if next_token else {}
        response = logs.describe_resource_policies(**request)
        policies.extend(response.get("resourcePolicies", []))
        next_token = response.get("nextToken")
        if not next_token:
            break
    existing_policy = next(
        (
            item
            for item in policies
            if item.get("policyName") == TRANSACTION_SEARCH_POLICY_NAME
        ),
        None,
    )
    existing_document = None
    if existing_policy:
        try:
            existing_document = json.loads(existing_policy["policyDocument"])
        except (KeyError, json.JSONDecodeError):
            pass
    if existing_document != policy:
        logs.put_resource_policy(
            policyName=TRANSACTION_SEARCH_POLICY_NAME,
            policyDocument=json.dumps(policy),
        )
        print("Transaction Search: created or updated the aws/spans log policy.")
    else:
        print("Transaction Search: aws/spans log policy is already configured.")

    indexing_rules = []
    next_token = None
    while True:
        request = {"NextToken": next_token} if next_token else {}
        response = xray.get_indexing_rules(**request)
        indexing_rules.extend(response.get("IndexingRules", []))
        next_token = response.get("NextToken")
        if not next_token:
            break
    default_rule = next(
        (item for item in indexing_rules if item.get("Name") == "Default"),
        None,
    )
    if default_rule is None:
        raise RuntimeError("X-Ray has no Default indexing rule to enable tracing.")
    sampling_percentage = (
        default_rule.get("Rule", {})
        .get("Probabilistic", {})
        .get("DesiredSamplingPercentage")
    )
    if sampling_percentage != 100.0:
        xray.update_indexing_rule(
            Name="Default",
            Rule={"Probabilistic": {"DesiredSamplingPercentage": 100.0}},
        )
        print("Transaction Search: set the Default trace sampling rate to 100%.")
    else:
        print("Transaction Search: Default trace sampling is already 100%.")

    def span_log_group_exists() -> bool:
        groups = logs.describe_log_groups(
            logGroupNamePrefix=TRANSACTION_SEARCH_SPAN_LOG_GROUP
        ).get("logGroups", [])
        return any(
            group.get("logGroupName") == TRANSACTION_SEARCH_SPAN_LOG_GROUP
            for group in groups
        )

    def set_destination(destination_name: str) -> None:
        deadline = time.monotonic() + 60
        while True:
            try:
                xray.update_trace_segment_destination(
                    Destination=destination_name
                )
                return
            except ClientError as error:
                code = error.response.get("Error", {}).get("Code")
                if (
                    code not in {"AccessDeniedException", "InvalidRequestException"}
                    or time.monotonic() >= deadline
                ):
                    raise
                current = xray.get_trace_segment_destination()
                if current.get("Destination") == destination_name:
                    return
                time.sleep(5)

    destination_state = xray.get_trace_segment_destination()
    destination = destination_state.get("Destination")
    if destination == "CloudWatchLogs" and not span_log_group_exists():
        set_destination("XRay")
        destination = "XRay"
    if destination != "CloudWatchLogs":
        set_destination("CloudWatchLogs")
        print("Transaction Search: enabled the CloudWatch Logs trace destination.")
    else:
        print("Transaction Search: CloudWatch Logs trace destination is already enabled.")

    if not span_log_group_exists():
        deadline = time.monotonic() + 180
        while not span_log_group_exists() and time.monotonic() < deadline:
            time.sleep(5)
    if not span_log_group_exists():
        raise TimeoutError("X-Ray did not create the aws/spans log group.")

    destination_state = xray.get_trace_segment_destination()
    if destination_state.get("Destination") != "CloudWatchLogs":
        raise RuntimeError("X-Ray did not accept the CloudWatch Logs destination.")
    if destination_state.get("Status") == "ACTIVE":
        print("Transaction Search: CloudWatch Logs destination is ACTIVE.")
    else:
        status = destination_state.get("Status", "unknown")
        print(
            "Transaction Search: CloudWatch Logs destination is "
            f"{status}; AWS is still applying the change."
        )


def deploy_runtime(
    role_arn: str,
    model_profile_id: str,
    guardrail_arn: str,
    guardrail_version: str,
) -> None:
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
                "STATE_TABLE_NAME": STATE_TABLE_NAME,
                "GUARDRAIL_ARN": guardrail_arn,
                "GUARDRAIL_VERSION": guardrail_version,
            }.items()
        ]
        project_file.write_text(
            json.dumps(project, indent=2) + "\n",
            encoding="utf-8",
        )
        run_agentcore(["deploy", "--yes", "--region", REGION], CLI_PROJECT)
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
    ensure_transaction_search()
    stage_runtime_files()
    deploy_foundation(model_profile_id, foundation_model_id)
    outputs = foundation_outputs()
    deploy_runtime(
        outputs["RuntimeRoleArn"],
        model_profile_id,
        outputs["GuardrailArn"],
        outputs["GuardrailVersion"],
    )
    print(f"Deployment finished in {REGION}.")
    print("The account-level CDKToolkit and Transaction Search settings are shared resources.")
    print("Remove the demo resources with: uv run python 05_cloud/cleanup.py")


if __name__ == "__main__":
    main()
