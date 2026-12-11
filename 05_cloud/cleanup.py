import json
import sys
import time
from pathlib import Path

from botocore.exceptions import ClientError

from aws_resources import (
    AGENTCORE_STACK_NAME,
    FOUNDATION_STACK_NAME,
    REGION,
    RUNTIME_NAME,
    STATE_TABLE_NAME,
    aws_client,
    list_agent_runtimes,
)

PROJECT_ROOT = Path(__file__).resolve().parent
AGENTCORE_STATE_FILE = PROJECT_ROOT / "agentcore" / ".cli" / "deployed-state.json"
LOG_GROUP_PREFIX = "/aws/bedrock-agentcore/runtimes/"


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


def demo_runtimes(control, known_runtime_ids: set[str]) -> list[dict[str, object]]:
    return [
        runtime
        for runtime in list_agent_runtimes(control)
        if runtime.get("agentRuntimeId") in known_runtime_ids
        or runtime.get("agentRuntimeName") == RUNTIME_NAME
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
    for page in paginator.paginate(logGroupNamePrefix=LOG_GROUP_PREFIX):
        for group in page.get("logGroups", []):
            name = group["logGroupName"]
            if RUNTIME_NAME in name.lower() or any(
                runtime_id in name for runtime_id in runtime_ids
            ):
                names.append(name)
    return names


def remove_runtime_logs(logs, runtime_ids: set[str]) -> None:
    for name in runtime_log_groups(logs, runtime_ids):
        try:
            logs.delete_log_group(logGroupName=name)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
                raise


def remove_orphan_state_table(dynamodb) -> None:
    try:
        dynamodb.describe_table(TableName=STATE_TABLE_NAME)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
            return
        raise
    dynamodb.delete_table(TableName=STATE_TABLE_NAME)
    dynamodb.get_waiter("table_not_exists").wait(
        TableName=STATE_TABLE_NAME,
        WaiterConfig={"Delay": 5, "MaxAttempts": 60},
    )


def delete_stack_if_present(cloudformation, stack_name: str) -> None:
    if not stack_exists(cloudformation, stack_name):
        return
    cloudformation.delete_stack(StackName=stack_name)
    wait_for_stack_removal(cloudformation, stack_name)


def main() -> None:
    configure_console_encoding()
    cloudformation = aws_client("cloudformation")
    control = aws_client("bedrock-agentcore-control")
    logs = aws_client("logs")
    dynamodb = aws_client("dynamodb")
    runtime_ids = runtime_ids_from_stack(cloudformation) | {
        str(runtime["agentRuntimeId"])
        for runtime in list_agent_runtimes(control, RUNTIME_NAME)
        if isinstance(runtime.get("agentRuntimeId"), str)
    }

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

    try:
        dynamodb.describe_table(TableName=STATE_TABLE_NAME)
        table_exists = True
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
            raise
        table_exists = False

    print(f"Cleanup verification in {REGION}:")
    print(f"  Demo stacks: {remaining_stacks or 'absent'}")
    print(f"  Runtime IDs: {sorted(remaining_runtimes) or 'absent'}")
    print(f"  State table: {'present' if table_exists else 'absent'}")
    print(f"  Runtime log groups: {remaining_logs or 'absent'}")

    if remaining_stacks or remaining_runtimes or table_exists or remaining_logs:
        raise RuntimeError("Cleanup verification found remaining demo resources.")
    print("Demo resources are removed. Shared CDK bootstrap and Transaction Search remain.")


if __name__ == "__main__":
    main()
