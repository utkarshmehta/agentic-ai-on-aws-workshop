import os
import shutil
import subprocess
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.client import BaseClient

REGION = "us-east-1"
FOUNDATION_STACK_NAME = "CampusHelpdeskFoundation"
AGENTCORE_STACK_NAME = "AgentCore-campushelpdesk-default"
RUNTIME_NAME = "campushelpdesk"
STATE_TABLE_NAME = "CampusHelpdeskState"


def aws_client(
    service_name: str,
    config: Config | None = None,
) -> BaseClient:
    options: dict[str, object] = {"region_name": REGION}
    if config is not None:
        options["config"] = config
    return boto3.client(service_name, **options)


def find_agentcore() -> list[str]:
    executable = (
        shutil.which("agentcore.cmd")
        if os.name == "nt"
        else shutil.which("agentcore")
    )
    if executable is None:
        raise RuntimeError(
            "AgentCore CLI 1.7.0 is required. Install it with "
            "`npm.cmd install -g @aws/agentcore@1.7.0` on Windows or "
            "`npm install -g @aws/agentcore@1.7.0` on macOS/Linux."
        )
    return ["cmd.exe", "/d", "/c", executable] if os.name == "nt" else [executable]


def run_agentcore(
    arguments: list[str],
    cwd: Path,
    check: bool = True,
    hide: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the AgentCore CLI. `hide`, such as the account number, is shown as asterisks in its output, which is
    printed line by line as it arrives, so a live demo never shows it."""
    if hide:
        process = subprocess.Popen(
            [*find_agentcore(), *arguments],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line.replace(hide, "*" * len(hide)), end="", flush=True)
        returncode = process.wait()
        if check and returncode:
            raise subprocess.CalledProcessError(returncode, process.args)
        return subprocess.CompletedProcess(process.args, returncode)
    return subprocess.run(
        [*find_agentcore(), *arguments],
        cwd=cwd,
        check=check,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def run_aws(
    arguments: list[str],
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    executable = shutil.which("aws.exe") or shutil.which("aws")
    if executable is None:
        raise RuntimeError("AWS CLI v2 is required; install it and configure AWS access.")
    environment = {
        **os.environ,
        "AWS_DEFAULT_REGION": REGION,
        "AWS_REGION": REGION,
    }
    return subprocess.run(
        [executable, *arguments],
        check=True,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
        env=environment,
    )


def list_agent_runtimes(
    client: BaseClient,
    runtime_name: str | None = None,
) -> list[dict[str, object]]:
    runtimes: list[dict[str, object]] = []
    request: dict[str, object] = {"maxResults": 100}
    while True:
        response = client.list_agent_runtimes(**request)
        runtimes.extend(
            runtime
            for runtime in response.get("agentRuntimes", [])
            if runtime_name is None or runtime.get("agentRuntimeName") == runtime_name
        )
        token = response.get("nextToken")
        if not token:
            return runtimes
        request["nextToken"] = token
