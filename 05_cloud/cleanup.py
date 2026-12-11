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
    run_agentcore,
)

PROJECT_ROOT = Path(__file__).resolve().parent
AGENTCORE_PROJECT = PROJECT_ROOT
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
    if not stack_exists(cloudformation, AGENTCORE_STACK_NAME):
        print(f"AgentCore stack {AGENTCORE_STACK_NAME} is already absent.")
        return

    project_file = PROJECT_ROOT / "agentcore" / "agentcore.json"
    original = project_file.read_bytes()
    try:
        run_agentcore(
            ["remove", "runtime", "--name", RUNTIME_NAME],
            AGENTCORE_PROJECT,
        )
        run_agentcore(
            ["deploy", "--yes", "--region", REGION],
            AGENTCORE_PROJECT,
        )
    finally:
        project_file.write_bytes(original)
    wait_for_stack_removal(cloudformation, AGENTCORE_STACK_NAME)


def delete_remaining_runtimes(control) -> set[str]:
    for _ in range(60):
        runtimes = list_agent_runtimes(control, RUNTIME_NAME)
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
        for runtime in list_agent_runtimes(control, RUNTIME_NAME)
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
    runtime_ids = {
        str(runtime["agentRuntimeId"])
        for runtime in list_agent_runtimes(control, RUNTIME_NAME)
        if isinstance(runtime.get("agentRuntimeId"), str)
    }

    remove_agentcore_runtime(cloudformation)
    delete_stack_if_present(cloudformation, FOUNDATION_STACK_NAME)
    remove_orphan_state_table(dynamodb)

    remaining_runtimes = delete_remaining_runtimes(control)
    remove_runtime_logs(logs, runtime_ids | remaining_runtimes)

    remaining_stacks = [
        name
        for name in (AGENTCORE_STACK_NAME, FOUNDATION_STACK_NAME)
        if stack_exists(cloudformation, name)
    ]
    remaining_runtimes = {
        str(runtime.get("agentRuntimeId"))
        for runtime in list_agent_runtimes(control, RUNTIME_NAME)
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
