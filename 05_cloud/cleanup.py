import argparse
import json
import sys
import time
from pathlib import Path

from botocore.exceptions import ClientError

from aws_resources import (
    AGENTCORE_STACK_NAME,
    FOUNDATION_STACK_NAME,
    REGION,
    STATE_TABLE_NAME,
    aws_client,
    list_agent_runtimes,
)
from shared_settings import (
    STATE_FILE as SHARED_SETTINGS_STATE_FILE,
    load_state,
    policy_fingerprint,
    save_state,
)

PROJECT_ROOT = Path(__file__).resolve().parent
AGENTCORE_STATE_FILE = PROJECT_ROOT / "agentcore" / ".cli" / "deployed-state.json"
LOG_GROUP_PREFIX = "/aws/bedrock-agentcore/runtimes/"
CDK_BOOTSTRAP_STACK_NAME = "CDKToolkit"
SHARED_POLICY_NAMES = {
    "CampusHelpdeskTransactionSearch",
    "TransactionSearchXRayAccess",
}


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")


def stack_exists(cloudformation, stack_name: str) -> bool:
    try:
        cloudformation.describe_stacks(StackName=stack_name)
        return True
    except ClientError as error:
        if (
            error.response.get("Error", {}).get("Code") == "ValidationError"
            and "does not exist" in error.response.get("Error", {}).get("Message", "")
        ):
            return False
        raise


def wait_for_stack_removal(cloudformation, stack_name: str) -> None:
    if not stack_exists(cloudformation, stack_name):
        return
    cloudformation.get_waiter("stack_delete_complete").wait(
        StackName=stack_name,
        WaiterConfig={"Delay": 10, "MaxAttempts": 60},
    )


def remove_agentcore_runtime(cloudformation) -> None:
    if stack_exists(cloudformation, AGENTCORE_STACK_NAME):
        cloudformation.delete_stack(StackName=AGENTCORE_STACK_NAME)
        wait_for_stack_removal(cloudformation, AGENTCORE_STACK_NAME)
        print(f"Deleted AgentCore stack {AGENTCORE_STACK_NAME}.")
    else:
        print(f"AgentCore stack {AGENTCORE_STACK_NAME} is already absent.")

    AGENTCORE_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    AGENTCORE_STATE_FILE.write_text(
        json.dumps({"targets": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Reset the local AgentCore deployed state.")


def runtime_ids_from_stack(cloudformation) -> set[str]:
    if not stack_exists(cloudformation, AGENTCORE_STACK_NAME):
        return set()
    resources = cloudformation.list_stack_resources(
        StackName=AGENTCORE_STACK_NAME
    ).get("StackResourceSummaries", [])
    return {
        str(resource["PhysicalResourceId"])
        for resource in resources
        if resource.get("ResourceType") == "AWS::BedrockAgentCore::Runtime"
        and resource.get("PhysicalResourceId")
    }


def runtime_ids_from_state(path: Path = AGENTCORE_STATE_FILE) -> set[str]:
    if not path.exists():
        return set()
    state = json.loads(path.read_text(encoding="utf-8"))
    runtime_ids = set()
    for target in state.get("targets", {}).values():
        runtimes = target.get("resources", {}).get("runtimes", {})
        for runtime in runtimes.values():
            runtime_id = runtime.get("runtimeId")
            runtime_arn = runtime.get("runtimeArn")
            if isinstance(runtime_id, str):
                runtime_ids.add(runtime_id)
            elif isinstance(runtime_arn, str):
                runtime_ids.add(runtime_arn.rsplit("/", 1)[-1])
    return runtime_ids


def demo_runtimes(control, known_runtime_ids: set[str]) -> list[dict[str, object]]:
    return [
        runtime
        for runtime in list_agent_runtimes(control)
        if runtime.get("agentRuntimeId") in known_runtime_ids
    ]


def delete_remaining_runtimes(
    control,
    known_runtime_ids: set[str],
) -> set[str]:
    for _ in range(60):
        runtimes = demo_runtimes(control, known_runtime_ids)
        if not runtimes:
            return set()
        for runtime in runtimes:
            runtime_id = runtime.get("agentRuntimeId")
            status = runtime.get("status")
            if not isinstance(runtime_id, str):
                raise RuntimeError("AgentCore returned a runtime without an ID.")
            if status not in {"DELETING", "DELETE_IN_PROGRESS"}:
                control.delete_agent_runtime(agentRuntimeId=runtime_id)
        time.sleep(10)
    remaining = {
        str(runtime.get("agentRuntimeId"))
        for runtime in demo_runtimes(control, known_runtime_ids)
    }
    return remaining


def runtime_log_groups(logs, runtime_ids: set[str]) -> list[str]:
    names: list[str] = []
    paginator = logs.get_paginator("describe_log_groups")
    runtime_log_group_names = {
        name
        for runtime_id in runtime_ids
        for name in (
            f"{LOG_GROUP_PREFIX}{runtime_id}",
            f"{LOG_GROUP_PREFIX}{runtime_id}-DEFAULT",
        )
    }
    for page in paginator.paginate(logGroupNamePrefix=LOG_GROUP_PREFIX):
        for group in page.get("logGroups", []):
            name = group["logGroupName"]
            if name in runtime_log_group_names:
                names.append(name)
    return names


def remove_runtime_logs(logs, runtime_ids: set[str]) -> None:
    for name in runtime_log_groups(logs, runtime_ids):
        try:
            logs.delete_log_group(logGroupName=name)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
                raise


def state_table_status(dynamodb) -> str:
    try:
        table = dynamodb.describe_table(TableName=STATE_TABLE_NAME)["Table"]
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
            return "absent"
        raise
    tags = dynamodb.list_tags_of_resource(
        ResourceArn=table["TableArn"]
    ).get("Tags", [])
    if any(
        tag.get("Key") == "aws:cloudformation:stack-name"
        and tag.get("Value") == FOUNDATION_STACK_NAME
        for tag in tags
    ):
        return "present-owned"
    return "present-unowned"


def remove_orphan_state_table(dynamodb) -> str:
    status = state_table_status(dynamodb)
    if status != "present-owned":
        if status == "present-unowned":
            print(
                f"Retained {STATE_TABLE_NAME}; its CloudFormation stack tag "
                "does not match the demo."
            )
        return status
    dynamodb.delete_table(TableName=STATE_TABLE_NAME)
    dynamodb.get_waiter("table_not_exists").wait(
        TableName=STATE_TABLE_NAME,
        WaiterConfig={"Delay": 5, "MaxAttempts": 60},
    )
    return "absent"


def delete_stack_if_present(cloudformation, stack_name: str) -> None:
    if not stack_exists(cloudformation, stack_name):
        return
    cloudformation.delete_stack(StackName=stack_name)
    wait_for_stack_removal(cloudformation, stack_name)


def empty_s3_bucket(s3, bucket_name: str) -> None:
    paginator = s3.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket_name):
        objects = [
            {"Key": item["Key"], "VersionId": item["VersionId"]}
            for item in page.get("Versions", []) + page.get("DeleteMarkers", [])
        ]
        for offset in range(0, len(objects), 1000):
            response = s3.delete_objects(
                Bucket=bucket_name,
                Delete={"Objects": objects[offset : offset + 1000], "Quiet": True},
            )
            if response.get("Errors"):
                raise RuntimeError(
                    f"Could not empty the CDK bootstrap S3 bucket {bucket_name}: "
                    f"{response['Errors']}"
                )


def empty_ecr_repository(ecr, repository_name: str) -> None:
    paginator = ecr.get_paginator("describe_images")
    image_ids = []
    for page in paginator.paginate(repositoryName=repository_name):
        image_ids.extend(
            {"imageDigest": image["imageDigest"]}
            for image in page.get("imageDetails", [])
        )
    for offset in range(0, len(image_ids), 100):
        response = ecr.batch_delete_image(
            repositoryName=repository_name,
            imageIds=image_ids[offset : offset + 100],
        )
        if response.get("failures"):
            raise RuntimeError(
                f"Could not empty the CDK bootstrap ECR repository "
                f"{repository_name}: {response['failures']}"
            )


def shared_resource_policies(logs) -> dict[str, dict[str, object]]:
    policies = {}
    next_token = None
    while True:
        request = {"nextToken": next_token} if next_token else {}
        response = logs.describe_resource_policies(**request)
        for policy in response.get("resourcePolicies", []):
            name = policy.get("policyName")
            if name in SHARED_POLICY_NAMES:
                policies[name] = policy
        next_token = response.get("nextToken")
        if not next_token:
            return policies


def remove_shared_settings(
    cloudformation,
    logs,
    xray,
    s3,
    ecr,
    state_file: Path = SHARED_SETTINGS_STATE_FILE,
) -> None:
    state = load_state(state_file)
    if not state["bootstrap_stack_created"] and not state[
        "previous_trace_destination"
    ] and not state["created_resource_policies"]:
        print("No demo-owned shared settings are recorded; nothing was changed.")
        return

    previous_destination = state.get("previous_trace_destination")
    if previous_destination:
        current = xray.get_trace_segment_destination().get("Destination")
        if current == "CloudWatchLogs":
            xray.update_trace_segment_destination(
                Destination=previous_destination
            )
            if (
                xray.get_trace_segment_destination().get("Destination")
                != previous_destination
            ):
                raise RuntimeError("Could not restore the previous trace destination.")
            print(f"Restored the trace destination to {previous_destination}.")
            state["previous_trace_destination"] = None
            save_state(state, state_file)
        elif current == previous_destination:
            state["previous_trace_destination"] = None
            save_state(state, state_file)
        else:
            print(
                "Left the trace destination unchanged because it no longer "
                "matches this demo's setting."
            )

    current_policies = shared_resource_policies(logs)
    for name, fingerprint in list(state["created_resource_policies"].items()):
        policy = current_policies.get(name)
        if policy is None:
            state["created_resource_policies"].pop(name)
            save_state(state, state_file)
            continue
        if policy_fingerprint(policy.get("policyDocument", "")) != fingerprint:
            print(f"Retained modified resource policy {name}.")
            continue
        logs.delete_resource_policy(policyName=name)
        state["created_resource_policies"].pop(name)
        save_state(state, state_file)
        print(f"Deleted demo resource policy {name}.")

    if state["bootstrap_stack_created"]:
        if stack_exists(cloudformation, CDK_BOOTSTRAP_STACK_NAME):
            resources = cloudformation.list_stack_resources(
                StackName=CDK_BOOTSTRAP_STACK_NAME
            ).get("StackResourceSummaries", [])
            for resource in resources:
                resource_id = resource.get("PhysicalResourceId")
                if not resource_id:
                    continue
                if resource.get("ResourceType") == "AWS::S3::Bucket":
                    empty_s3_bucket(s3, resource_id)
                elif resource.get("ResourceType") == "AWS::ECR::Repository":
                    empty_ecr_repository(ecr, resource_id)
            cloudformation.delete_stack(StackName=CDK_BOOTSTRAP_STACK_NAME)
            wait_for_stack_removal(cloudformation, CDK_BOOTSTRAP_STACK_NAME)
            if stack_exists(cloudformation, CDK_BOOTSTRAP_STACK_NAME):
                raise RuntimeError("The CDK bootstrap stack still exists.")
            print(f"Deleted the demo-created {CDK_BOOTSTRAP_STACK_NAME} stack.")
        state["bootstrap_stack_created"] = False
        save_state(state, state_file)

    unresolved = (
        state["bootstrap_stack_created"]
        or state["previous_trace_destination"]
        or state["created_resource_policies"]
    )
    if not unresolved:
        state_file.unlink(missing_ok=True)
    print(
        "Shared cleanup leaves Application Signals discovery, its service-linked "
        "role and log group, the aws/spans log group and any retained span data, "
        "and the Default X-Ray sampling rate unchanged."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove the campus helpdesk demo.")
    parser.add_argument(
        "--remove-shared-settings",
        action="store_true",
        help="Also undo demo-owned Transaction Search settings and CDK bootstrap.",
    )
    args = parser.parse_args()
    configure_console_encoding()
    cloudformation = aws_client("cloudformation")
    control = aws_client("bedrock-agentcore-control")
    logs = aws_client("logs")
    dynamodb = aws_client("dynamodb")
    runtime_ids = runtime_ids_from_stack(cloudformation) | runtime_ids_from_state()

    remove_agentcore_runtime(cloudformation)
    delete_stack_if_present(cloudformation, FOUNDATION_STACK_NAME)
    remove_orphan_state_table(dynamodb)

    remaining_runtimes = delete_remaining_runtimes(control, runtime_ids)
    remove_runtime_logs(logs, runtime_ids | remaining_runtimes)

    remaining_stacks = [
        name
        for name in (AGENTCORE_STACK_NAME, FOUNDATION_STACK_NAME)
        if stack_exists(cloudformation, name)
    ]
    remaining_runtimes = {
        str(runtime.get("agentRuntimeId"))
        for runtime in demo_runtimes(control, runtime_ids)
    }
    remaining_logs = runtime_log_groups(logs, runtime_ids | remaining_runtimes)

    table_status = state_table_status(dynamodb)

    print(f"Cleanup verification in {REGION}:")
    print(f"  Demo stacks: {remaining_stacks or 'absent'}")
    print(f"  Runtime IDs: {sorted(remaining_runtimes) or 'absent'}")
    table_display = (
        "present (not owned by demo; retained)"
        if table_status == "present-unowned"
        else "present (owned by demo)"
        if table_status == "present-owned"
        else table_status
    )
    print(f"  State table: {table_display}")
    print(f"  Runtime log groups: {remaining_logs or 'absent'}")

    if remaining_stacks or remaining_runtimes or table_status == "present-owned" or remaining_logs:
        raise RuntimeError("Cleanup verification found remaining demo resources.")
    policy_names = sorted(shared_resource_policies(logs))
    policy_display = ", ".join(policy_names) if policy_names else "none found"
    print(
        "Demo resources are removed. Shared leftovers: CDKToolkit and its S3 "
        "asset bucket (including the CodeZip package), ECR repository, KMS key "
        "alias/cdk-hnb659fds-assets-key, IAM roles/policies and SSM "
        "version; Transaction Search with the "
        "CloudWatch Logs destination, 100% Default sampling and its X-Ray "
        f"delivery policy/policies ({policy_display}); the aws/spans log group "
        "and span data; the "
        "/aws/application-signals/data log group; and the "
        "AWSServiceRoleForCloudWatchApplicationSignals service-linked role."
    )
    if args.remove_shared_settings:
        remove_shared_settings(
            cloudformation,
            logs,
            aws_client("xray"),
            aws_client("s3"),
            aws_client("ecr"),
        )


if __name__ == "__main__":
    main()
