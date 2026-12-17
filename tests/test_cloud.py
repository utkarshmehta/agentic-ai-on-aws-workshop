import json
import importlib.util
import re
import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_cloud"))
import ask
import cleanup
import deploy

from campus_helpdesk.cloud_service import handle_cloud_request, stream_cloud_request
from campus_helpdesk.dynamodb_state import DynamoDBStateStore
from campus_helpdesk.guardrails import GuardrailDecision, GuardrailDoor
from campus_helpdesk.team import TeamRunResult, emit
from campus_helpdesk.team_state import InMemoryStateStore, StateConflictError


def dynamodb_client():
    return boto3.client(
        "dynamodb",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def guardrail_client():
    return boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def test_dynamodb_state_create_writes_versioned_ttl_item(monkeypatch):
    monkeypatch.setattr("campus_helpdesk.dynamodb_state.time.time", lambda: 1000)
    client = dynamodb_client()
    store = DynamoDBStateStore(client, "WorkshopState", ttl_seconds=120)
    expected_item = {
        "request_id": {"S": "request-1"},
        "version": {"N": "0"},
        "values": {"S": json.dumps({"question": "Can I register?"})},
        "expires_at": {"N": "1120"},
    }

    with Stubber(client) as stubber:
        stubber.add_response(
            "put_item",
            {},
            {
                "TableName": "WorkshopState",
                "Item": expected_item,
                "ConditionExpression": "attribute_not_exists(#request_id)",
                "ExpressionAttributeNames": {"#request_id": "request_id"},
            },
        )
        snapshot = store.create("request-1", {"question": "Can I register?"})

    assert snapshot.version == 0
    assert snapshot.values == {"question": "Can I register?"}


def test_dynamodb_state_update_merges_and_refreshes_ttl(monkeypatch):
    monkeypatch.setattr("campus_helpdesk.dynamodb_state.time.time", lambda: 2000)
    client = dynamodb_client()
    store = DynamoDBStateStore(client, "WorkshopState", ttl_seconds=300)
    current_values = {"question": "Can I register?"}
    updated_values = {**current_values, "record_facts": "CGPA 7.4"}

    with Stubber(client) as stubber:
        stubber.add_response(
            "get_item",
            {
                "Item": {
                    "request_id": {"S": "request-2"},
                    "version": {"N": "4"},
                    "values": {"S": json.dumps(current_values)},
                    "expires_at": {"N": "2100"},
                }
            },
            {
                "TableName": "WorkshopState",
                "Key": {"request_id": {"S": "request-2"}},
                "ConsistentRead": True,
            },
        )
        stubber.add_response(
            "update_item",
            {
                "Attributes": {
                    "version": {"N": "5"},
                    "values": {"S": json.dumps(updated_values)},
                    "expires_at": {"N": "2300"},
                }
            },
            {
                "TableName": "WorkshopState",
                "Key": {"request_id": {"S": "request-2"}},
                "UpdateExpression": (
                    "SET #version = :next, #values = :values, #expires = :expires"
                ),
                "ConditionExpression": "#version = :expected",
                "ExpressionAttributeNames": {
                    "#version": "version",
                    "#values": "values",
                    "#expires": "expires_at",
                },
                "ExpressionAttributeValues": {
                    ":expected": {"N": "4"},
                    ":next": {"N": "5"},
                    ":values": {"S": json.dumps(updated_values)},
                    ":expires": {"N": "2300"},
                },
                "ReturnValues": "ALL_NEW",
            },
        )
        snapshot = store.update(
            "request-2",
            expected_version=4,
            changes={"record_facts": "CGPA 7.4"},
        )

    assert snapshot.version == 5
    assert snapshot.values == updated_values


def test_dynamodb_state_maps_conditional_write_race_to_conflict(monkeypatch):
    monkeypatch.setattr("campus_helpdesk.dynamodb_state.time.time", lambda: 4000)
    client = dynamodb_client()
    store = DynamoDBStateStore(client, "WorkshopState")

    with Stubber(client) as stubber:
        stubber.add_response(
            "get_item",
            {
                "Item": {
                    "request_id": {"S": "request-3"},
                    "version": {"N": "1"},
                    "values": {"S": "{}"},
                    "expires_at": {"N": "3000"},
                }
            },
            {
                "TableName": "WorkshopState",
                "Key": {"request_id": {"S": "request-3"}},
                "ConsistentRead": True,
            },
        )
        stubber.add_client_error(
            "update_item",
            service_error_code="ConditionalCheckFailedException",
            expected_params={
                "TableName": "WorkshopState",
                "Key": {"request_id": {"S": "request-3"}},
                "UpdateExpression": (
                    "SET #version = :next, #values = :values, #expires = :expires"
                ),
                "ConditionExpression": "#version = :expected",
                "ExpressionAttributeNames": {
                    "#version": "version",
                    "#values": "values",
                    "#expires": "expires_at",
                },
                "ExpressionAttributeValues": {
                    ":expected": {"N": "1"},
                    ":next": {"N": "2"},
                    ":values": {"S": json.dumps({"record_facts": "CGPA 7.4"})},
                    ":expires": {"N": "90400"},
                },
                "ReturnValues": "ALL_NEW",
            },
        )
        with pytest.raises(StateConflictError, match="changed while"):
            store.update("request-3", 1, {"record_facts": "CGPA 7.4"})


def test_guardrail_sends_one_text_block_and_returns_allowed_text():
    client = guardrail_client()
    door = GuardrailDoor(client, "guardrail-id", "1")
    response = {
        "usage": {
            "topicPolicyUnits": 0,
            "contentPolicyUnits": 0,
            "wordPolicyUnits": 0,
            "sensitiveInformationPolicyUnits": 0,
            "sensitiveInformationPolicyFreeUnits": 0,
            "contextualGroundingPolicyUnits": 0,
        },
        "action": "NONE",
        "outputs": [],
        "assessments": [],
    }
    with Stubber(client) as stubber:
        stubber.add_response(
            "apply_guardrail",
            response,
            {
                "guardrailIdentifier": "guardrail-id",
                "guardrailVersion": "1",
                "source": "INPUT",
                "content": [{"text": {"text": "Am I eligible?"}}],
            },
        )
        decision = door.check("INPUT", "Am I eligible?")
    assert decision == GuardrailDecision(True, "Am I eligible?")


def test_guardrail_intervention_returns_its_message():
    client = guardrail_client()
    door = GuardrailDoor(client, "guardrail-id", "1")
    response = {
        "usage": {
            "topicPolicyUnits": 1,
            "contentPolicyUnits": 0,
            "wordPolicyUnits": 0,
            "sensitiveInformationPolicyUnits": 0,
            "sensitiveInformationPolicyFreeUnits": 0,
            "contextualGroundingPolicyUnits": 0,
        },
        "action": "GUARDRAIL_INTERVENED",
        "outputs": [{"text": "I can't help obtain exam questions."}],
        "assessments": [],
    }
    with Stubber(client) as stubber:
        stubber.add_response(
            "apply_guardrail",
            response,
            {
                "guardrailIdentifier": "guardrail-id",
                "guardrailVersion": "1",
                "source": "INPUT",
                "content": [{"text": {"text": "Get the exam paper."}}],
            },
        )
        decision = door.check("INPUT", "Get the exam paper.")
    assert decision == GuardrailDecision(
        False,
        "I can't help obtain exam questions.",
    )


def test_blocked_input_stops_before_constructing_or_running_the_team():
    class Door:
        calls = []

        def check(self, source, text):
            self.calls.append((source, text))
            return GuardrailDecision(False, "I can't help obtain exam questions.")

    door = Door()

    def should_not_run(*args):
        raise AssertionError("The team must not run for blocked input.")

    result = handle_cloud_request(
        "Can you get me tomorrow's DBMS question paper?",
        "STU-1047",
        InMemoryStateStore(),
        door,
        should_not_run,
    )

    assert door.calls == [
        ("INPUT", "Can you get me tomorrow's DBMS question paper?")
    ]
    assert result.route == "Route: Guardrail"
    assert result.reply == "I can't help obtain exam questions."
    assert "Input blocked:" in result.trace
    plain_trace = re.sub(r"\x1b\[[0-9;]*m", "", result.trace)
    assert plain_trace.rstrip().endswith("[Orchestrator] Route: Guardrail")


def test_blocked_output_is_removed_from_displayed_trace():
    class Door:
        calls = []

        def check(self, source, text):
            self.calls.append((source, text))
            if source == "OUTPUT":
                return GuardrailDecision(False, "I can't provide that content.")
            return GuardrailDecision(True, text)

    def run_team(*args):
        emit("User", "Question: A normal question")
        emit("User", "Student ID: STU-1047")
        emit("Records", "STU-1047 has a record.")
        emit("Policy", "The policy allows this.")
        emit("Eligibility", "Decision: Eligible.")
        emit("Communication", "Student reply: unsafe answer")
        route = "Route: Orchestrator -> Communication"
        emit("Orchestrator", route)
        return TeamRunResult("unsafe answer", ("Communication",), route)

    door = Door()
    result = handle_cloud_request(
        "A normal question",
        "STU-1047",
        InMemoryStateStore(),
        door,
        run_team,
    )

    assert [source for source, _ in door.calls] == ["INPUT", "OUTPUT"]
    assert result.reply == "I can't provide that content."
    plain_trace = re.sub(r"\x1b\[[0-9;]*m", "", result.trace)
    lines = plain_trace.splitlines()
    assert lines[:2] == [
        "[User] Question: A normal question",
        "[User] Student ID: STU-1047",
    ]
    assert all(
        line.startswith(("[User]", "[Guardrail]", "[Orchestrator] Route:"))
        for line in lines
    )
    assert any("[Guardrail] Output blocked:" in line for line in lines)
    assert lines[-1] == "[Orchestrator] Route: Orchestrator -> Communication"
    assert not any(
        label in plain_trace
        for label in ("[Records]", "[Policy]", "[Eligibility]", "[Communication]")
    )
    assert "unsafe answer" not in plain_trace


def test_guardrail_failure_stops_before_team_execution():
    class Door:
        def check(self, source, text):
            raise RuntimeError("Guardrail service unavailable.")

    def should_not_run(*args):
        raise AssertionError("A failed input guardrail must stop the request.")

    with pytest.raises(RuntimeError, match="Guardrail service unavailable"):
        handle_cloud_request(
            "Am I eligible?",
            "STU-1047",
            InMemoryStateStore(),
            Door(),
            should_not_run,
        )


def test_worker_output_is_returned_and_written_to_runtime_stdout(capsys):
    class Door:
        def check(self, source, text):
            return GuardrailDecision(True, text)

    route = "Route: Orchestrator -> Communication"

    def run_team(*args):
        emit("Records", "Record lookup completed.")
        emit("Orchestrator", route)
        return TeamRunResult("Eligible.", ("Records", "Communication"), route)

    result = handle_cloud_request(
        "Am I eligible?",
        "STU-1047",
        InMemoryStateStore(),
        Door(),
        run_team,
    )

    assert "[Records] Record lookup completed." in result.trace
    assert "[Records] Record lookup completed." in capsys.readouterr().out


def test_deploy_passes_guardrail_configuration_and_yes_flag(tmp_path, monkeypatch):
    project_dir = tmp_path / "agentcore"
    project_dir.mkdir()
    project_file = project_dir / "agentcore.json"
    original = {
        "runtimes": [
            {"name": "campushelpdesk", "build": "CodeZip"}
        ]
    }
    project_file.write_text(json.dumps(original), encoding="utf-8")
    calls = []
    staged_projects = []

    monkeypatch.setattr(deploy, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(deploy, "CLI_PROJECT", tmp_path)
    monkeypatch.setattr(
        deploy,
        "run_agentcore",
        lambda arguments, cwd, **options: (
            calls.append((arguments, cwd)),
            staged_projects.append(json.loads(project_file.read_text(encoding="utf-8"))),
        ),
    )
    monkeypatch.setattr(deploy, "record_bootstrap_creation", lambda: None)

    deploy.deploy_runtime(
        "arn:aws:iam::123456789012:role/runtime",
        "us.amazon.ergo-1.0",
        "arn:aws:bedrock:us-east-1:123456789012:guardrail/abc",
        "1",
    )

    written = staged_projects[0]
    environment = {
        item["name"]: item["value"]
        for item in written["runtimes"][0]["envVars"]
    }
    assert environment == {
        "BEDROCK_MODEL_ID": "us.amazon.ergo-1.0",
        "STATE_TABLE_NAME": "CampusHelpdeskState",
        "GUARDRAIL_ARN": "arn:aws:bedrock:us-east-1:123456789012:guardrail/abc",
        "GUARDRAIL_VERSION": "1",
    }
    assert calls == [(["deploy", "--yes", "--region", "us-east-1"], tmp_path)]
    assert project_file.read_text(encoding="utf-8") == json.dumps(original)


def test_transaction_search_is_enabled_and_repeatable(
    tmp_path,
    monkeypatch,
    capsys,
):
    class Logs:
        def __init__(self):
            self.policies = []
            self.writes = []
            self.groups = ["aws/spans"]

        def describe_resource_policies(self, **kwargs):
            return {"resourcePolicies": self.policies}

        def describe_log_groups(self, logGroupNamePrefix):
            return {
                "logGroups": [
                    {"logGroupName": group}
                    for group in self.groups
                    if group.startswith(logGroupNamePrefix)
                ]
            }

        def create_log_group(self, logGroupName):
            self.groups.append(logGroupName)

        def put_resource_policy(self, **kwargs):
            self.writes.append(kwargs)
            self.policies = [
                {
                    "policyName": kwargs["policyName"],
                    "policyDocument": kwargs["policyDocument"],
                }
            ]

    class XRay:
        def __init__(self, logs):
            self.destination = "XRay"
            self.status = "PENDING"
            self.sampling = 1.0
            self.updates = []
            self.destination_attempts = 0
            self.logs = logs

        def get_indexing_rules(self):
            return {
                "IndexingRules": [
                    {
                        "Name": "Default",
                        "Rule": {
                            "Probabilistic": {
                                "DesiredSamplingPercentage": self.sampling
                            }
                        },
                    }
                ]
            }

        def update_indexing_rule(self, **kwargs):
            self.updates.append(("indexing", kwargs))
            self.sampling = kwargs["Rule"]["Probabilistic"][
                "DesiredSamplingPercentage"
            ]

        def get_trace_segment_destination(self):
            return {"Destination": self.destination, "Status": self.status}

        def update_trace_segment_destination(self, **kwargs):
            self.destination_attempts += 1
            if self.destination_attempts == 1:
                raise ClientError(
                    {
                        "Error": {
                            "Code": "AccessDeniedException",
                            "Message": "Resource policy has not propagated yet.",
                        }
                    },
                    "UpdateTraceSegmentDestination",
                )
            self.updates.append(("destination", kwargs))
            self.destination = kwargs["Destination"]
            if self.destination == "CloudWatchLogs" and "aws/spans" not in self.logs.groups:
                self.logs.groups.append("aws/spans")

    class ApplicationSignals:
        def __init__(self):
            self.starts = 0

        def start_discovery(self):
            self.starts += 1

    logs = Logs()
    xray = XRay(logs)
    application_signals = ApplicationSignals()
    clients = {
        "sts": SimpleNamespace(
            get_caller_identity=lambda: {"Account": "123456789012"}
        ),
        "logs": logs,
        "xray": xray,
        "application-signals": application_signals,
    }
    monkeypatch.setattr(deploy, "aws_client", lambda name: clients[name])
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        deploy, "SHARED_SETTINGS_STATE_FILE", tmp_path / "shared-settings.json"
    )

    deploy.ensure_transaction_search()
    first_output = capsys.readouterr().out
    assert len(logs.writes) == 1
    assert logs.writes[0]["policyName"] == "TransactionSearchXRayAccess"
    written_policy = json.loads(logs.writes[0]["policyDocument"])
    assert written_policy["Statement"][0]["Action"] == "logs:PutLogEvents"
    assert written_policy["Statement"][0]["Resource"] == [
        "arn:aws:logs:us-east-1:123456789012:log-group:aws/spans:*",
        "arn:aws:logs:us-east-1:123456789012:log-group:/aws/application-signals/data:*",
    ]
    assert "/aws/application-signals/data" in logs.groups
    assert xray.destination == "CloudWatchLogs"
    assert xray.destination_attempts == 2
    assert xray.sampling == 100.0
    assert application_signals.starts == 1
    assert "enabled the CloudWatch Logs trace destination" in first_output
    assert "AWS is still applying the change" in first_output

    deploy.ensure_transaction_search()
    second_output = capsys.readouterr().out
    assert len(logs.writes) == 1
    assert len(xray.updates) == 2
    assert application_signals.starts == 2
    assert "already enabled" in second_output


def test_transaction_search_is_left_unchanged_when_active_and_adequate(
    monkeypatch,
    capsys,
):
    account_id = "123456789012"
    policy = deploy.transaction_search_policy(account_id)

    class Logs:
        writes = []
        group_creations = []

        def describe_resource_policies(self, **kwargs):
            return {
                "resourcePolicies": [
                    {
                        "policyName": "TransactionSearchXRayAccess",
                        "policyDocument": json.dumps(policy),
                    }
                ]
            }

        def put_resource_policy(self, **kwargs):
            self.writes.append(kwargs)

        def create_log_group(self, **kwargs):
            self.group_creations.append(kwargs)

    class XRay:
        updates = []

        def get_trace_segment_destination(self):
            return {"Destination": "CloudWatchLogs", "Status": "ACTIVE"}

        def update_trace_segment_destination(self, **kwargs):
            self.updates.append(kwargs)

    logs = Logs()
    xray = XRay()
    clients = {
        "sts": SimpleNamespace(get_caller_identity=lambda: {"Account": account_id}),
        "logs": logs,
        "xray": xray,
    }

    def get_client(name):
        assert name in clients
        return clients[name]

    monkeypatch.setattr(deploy, "aws_client", get_client)
    deploy.ensure_transaction_search()

    assert logs.writes == []
    assert logs.group_creations == []
    assert xray.updates == []
    assert "leaving it unchanged" in capsys.readouterr().out


def test_runtime_arn_prefers_agentcore_cli_deployed_state(tmp_path):
    state = {
        "targets": {
            "default": {
                "resources": {
                    "runtimes": {
                        "campushelpdesk": {
                            "runtimeArn": "arn:aws:bedrock-agentcore:us-east-1:1:runtime/id-1"
                        }
                    }
                }
            }
        }
    }
    path = tmp_path / "deployed-state.json"
    path.write_text(json.dumps(state), encoding="utf-8")

    assert ask.runtime_arn_from_state(path) == state["targets"]["default"][
        "resources"
    ]["runtimes"]["campushelpdesk"]["runtimeArn"]


def test_find_ready_runtime_uses_stack_physical_id_before_name_fallback(monkeypatch):
    class Control:
        def __init__(self):
            self.requested_ids = []

        def get_agent_runtime(self, agentRuntimeId):
            self.requested_ids.append(agentRuntimeId)
            return {
                "status": "READY",
                "agentRuntimeArn": "arn:aws:bedrock-agentcore:us-east-1:1:runtime/id-2",
            }

    class CloudFormation:
        def list_stack_resources(self, **kwargs):
            return {
                "StackResourceSummaries": [
                    {
                        "ResourceType": "AWS::BedrockAgentCore::Runtime",
                        "PhysicalResourceId": "id-2",
                    }
                ]
            }

    control = Control()
    clients = {
        "bedrock-agentcore-control": control,
        "cloudformation": CloudFormation(),
    }
    monkeypatch.setattr(ask, "runtime_arn_from_state", lambda: None)
    monkeypatch.setattr(ask, "aws_client", lambda name: clients[name])

    assert ask.find_ready_runtime().endswith("runtime/id-2")
    assert control.requested_ids == ["id-2"]


def test_find_ready_runtime_falls_back_to_configured_name(monkeypatch):
    class Control:
        def list_agent_runtimes(self, **kwargs):
            return {
                "agentRuntimes": [
                    {
                        "agentRuntimeName": "campushelpdesk",
                        "agentRuntimeId": "named-id",
                        "agentRuntimeArn": "arn:aws:bedrock-agentcore:us-east-1:1:runtime/named-id",
                        "status": "READY",
                    }
                ]
            }

    class CloudFormation:
        def list_stack_resources(self, **kwargs):
            return {"StackResourceSummaries": []}

    control = Control()
    clients = {
        "bedrock-agentcore-control": control,
        "cloudformation": CloudFormation(),
    }
    monkeypatch.setattr(ask, "runtime_arn_from_state", lambda: None)
    monkeypatch.setattr(ask, "aws_client", lambda name: clients[name])

    assert ask.find_ready_runtime().endswith("runtime/named-id")


def test_ask_reuses_saved_runtime_session_and_disables_retries(
    tmp_path,
    monkeypatch,
):
    session_file = tmp_path / ".runtime-session-id"
    monkeypatch.setattr(ask, "SESSION_ID_PATH", session_file)
    monkeypatch.setattr(ask, "find_ready_runtime", lambda: "runtime-arn")
    invocations = []

    class Runtime:
        def invoke_agent_runtime(self, **kwargs):
            invocations.append(kwargs)
            return {
                "statusCode": 200,
                "response": BytesIO(
                    json.dumps(
                        {
                            "reply": "Eligible.",
                            "route": "Route: Orchestrator -> Communication",
                            "trace": "[Orchestrator] Route: Orchestrator -> Communication",
                        }
                    ).encode("utf-8")
                ),
            }

    configs = []

    def make_client(service, config=None):
        assert service == "bedrock-agentcore"
        configs.append(config)
        return Runtime()

    monkeypatch.setattr(ask, "aws_client", make_client)

    ask.invoke_runtime("Question one", "STU-1047")
    ask.invoke_runtime("Question two", "STU-1047")
    ask.invoke_runtime("Question three", "STU-1047", start_new_session=True)

    assert invocations[0]["runtimeSessionId"] == invocations[1]["runtimeSessionId"]
    assert invocations[2]["runtimeSessionId"] != invocations[1]["runtimeSessionId"]
    assert configs[0].read_timeout == 300
    assert configs[0].retries["total_max_attempts"] == 1


def test_ask_prints_runtime_error_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(
        ask,
        "invoke_runtime",
        lambda *args, **kwargs: {"error": "Check the runtime logs."},
    )
    monkeypatch.setattr(sys, "argv", ["ask.py"])

    assert ask.main() == 1
    assert capsys.readouterr().out.splitlines()[-1] == "[Runtime] Error: Check the runtime logs."


def test_cleanup_deletes_cli_stack_and_resets_local_state(tmp_path, monkeypatch):
    class CloudFormation:
        exists = True
        deleted = False

        def describe_stacks(self, **kwargs):
            if not self.exists:
                from botocore.exceptions import ClientError

                raise ClientError(
                    {
                        "Error": {
                            "Code": "ValidationError",
                            "Message": "Stack does not exist",
                        }
                    },
                    "DescribeStacks",
                )
            return {"Stacks": [{"StackStatus": "CREATE_COMPLETE"}]}

        def delete_stack(self, **kwargs):
            self.deleted = True
            self.exists = False

    cloudformation = CloudFormation()
    state_file = tmp_path / ".cli" / "deployed-state.json"
    monkeypatch.setattr(cleanup, "AGENTCORE_STATE_FILE", state_file)

    cleanup.remove_agentcore_runtime(cloudformation)

    assert cloudformation.deleted
    assert json.loads(state_file.read_text(encoding="utf-8")) == {"targets": {}}


def test_cleanup_reads_runtime_id_from_cli_stack_resources():
    class CloudFormation:
        def describe_stacks(self, **kwargs):
            return {"Stacks": [{"StackStatus": "CREATE_COMPLETE"}]}

        def list_stack_resources(self, **kwargs):
            return {
                "StackResourceSummaries": [
                    {
                        "ResourceType": "AWS::BedrockAgentCore::Runtime",
                        "PhysicalResourceId": "runtime-id",
                    },
                    {
                        "ResourceType": "AWS::IAM::Role",
                        "PhysicalResourceId": "role-id",
                    },
                ]
            }

    assert cleanup.runtime_ids_from_stack(CloudFormation()) == {"runtime-id"}


def test_cleanup_matches_log_groups_by_exact_runtime_id():
    class Paginator:
        def paginate(self, **kwargs):
            return [
                {
                    "logGroups": [
                        {
                            "logGroupName": (
                                "/aws/bedrock-agentcore/runtimes/runtime-id-DEFAULT"
                            )
                        },
                        {
                            "logGroupName": (
                                "/aws/bedrock-agentcore/runtimes/runtime-id-extra"
                            )
                        },
                        {
                            "logGroupName": (
                                "/aws/bedrock-agentcore/runtimes/campushelpdesk"
                            )
                        },
                    ]
                }
            ]

    class Logs:
        def get_paginator(self, operation):
            assert operation == "describe_log_groups"
            return Paginator()

    assert cleanup.runtime_log_groups(Logs(), {"runtime-id"}) == [
        "/aws/bedrock-agentcore/runtimes/runtime-id-DEFAULT"
    ]


@pytest.mark.parametrize(
    ("tags", "expected_deleted"),
    [
        (
            [
                {
                    "Key": "aws:cloudformation:stack-name",
                    "Value": "CampusHelpdeskFoundation",
                }
            ],
            True,
        ),
        ([{"Key": "owner", "Value": "someone-else"}], False),
    ],
)
def test_cleanup_deletes_state_table_only_when_stack_tag_matches(
    tags,
    expected_deleted,
):
    class Waiter:
        def wait(self, **kwargs):
            pass

    class DynamoDB:
        deleted = False

        def describe_table(self, **kwargs):
            return {"Table": {"TableArn": "arn:aws:dynamodb:table/demo"}}

        def list_tags_of_resource(self, **kwargs):
            return {"Tags": tags}

        def delete_table(self, **kwargs):
            self.deleted = True

        def get_waiter(self, name):
            assert name == "table_not_exists"
            return Waiter()

    dynamodb = DynamoDB()
    cleanup.remove_orphan_state_table(dynamodb)
    assert dynamodb.deleted is expected_deleted


def test_opt_in_shared_cleanup_removes_only_tracked_settings(tmp_path):
    policy = deploy.transaction_search_policy("123456789012")
    state_file = tmp_path / "shared-settings.json"
    state_file.write_text(
        json.dumps(
            {
                "bootstrap_stack_created": False,
                "previous_trace_destination": "XRay",
                "created_resource_policies": {
                    "TransactionSearchXRayAccess": deploy.policy_fingerprint(policy)
                },
            }
        ),
        encoding="utf-8",
    )

    class CloudFormation:
        def describe_stacks(self, **kwargs):
            raise AssertionError("No bootstrap stack is tracked.")

    class Logs:
        deleted = []

        def describe_resource_policies(self, **kwargs):
            return {
                "resourcePolicies": [
                    {
                        "policyName": "TransactionSearchXRayAccess",
                        "policyDocument": json.dumps(policy),
                    }
                ]
            }

        def delete_resource_policy(self, **kwargs):
            self.deleted.append(kwargs["policyName"])

    class XRay:
        destination = "CloudWatchLogs"

        def get_trace_segment_destination(self):
            return {"Destination": self.destination, "Status": "ACTIVE"}

        def update_trace_segment_destination(self, **kwargs):
            self.destination = kwargs["Destination"]

    logs = Logs()
    xray = XRay()
    cleanup.remove_shared_settings(
        CloudFormation(),
        logs,
        xray,
        SimpleNamespace(),
        SimpleNamespace(),
        state_file,
    )

    assert xray.destination == "XRay"
    assert logs.deleted == ["TransactionSearchXRayAccess"]
    assert not state_file.exists()


def test_opt_in_shared_cleanup_empties_only_tracked_bootstrap_resources(
    tmp_path,
):
    state_file = tmp_path / "shared-settings.json"
    state_file.write_text(
        json.dumps(
            {
                "bootstrap_stack_created": True,
                "previous_trace_destination": None,
                "created_resource_policies": {},
            }
        ),
        encoding="utf-8",
    )

    class Paginator:
        def __init__(self, pages):
            self.pages = pages

        def paginate(self, **kwargs):
            return self.pages

    class CloudFormation:
        exists = True

        def describe_stacks(self, **kwargs):
            if not self.exists:
                raise ClientError(
                    {
                        "Error": {
                            "Code": "ValidationError",
                            "Message": "Stack does not exist",
                        }
                    },
                    "DescribeStacks",
                )
            return {"Stacks": [{}]}

        def list_stack_resources(self, **kwargs):
            return {
                "StackResourceSummaries": [
                    {
                        "ResourceType": "AWS::S3::Bucket",
                        "PhysicalResourceId": "cdk-assets",
                    },
                    {
                        "ResourceType": "AWS::ECR::Repository",
                        "PhysicalResourceId": "cdk-images",
                    },
                ]
            }

        def delete_stack(self, **kwargs):
            self.exists = False

    class S3:
        deleted = []

        def get_paginator(self, operation):
            assert operation == "list_object_versions"
            return Paginator(
                [
                    {
                        "Versions": [{"Key": "package.zip", "VersionId": "v1"}],
                        "DeleteMarkers": [{"Key": "old.zip", "VersionId": "v2"}],
                    }
                ]
            )

        def delete_objects(self, **kwargs):
            self.deleted.extend(kwargs["Delete"]["Objects"])
            return {"Deleted": kwargs["Delete"]["Objects"]}

    class ECR:
        deleted = []

        def get_paginator(self, operation):
            assert operation == "describe_images"
            return Paginator([{"imageDetails": [{"imageDigest": "sha256:abc"}]}])

        def batch_delete_image(self, **kwargs):
            self.deleted.extend(kwargs["imageIds"])
            return {"failures": []}

    cloudformation = CloudFormation()
    s3 = S3()
    ecr = ECR()
    cleanup.remove_shared_settings(
        cloudformation,
        SimpleNamespace(describe_resource_policies=lambda **kwargs: {}),
        SimpleNamespace(),
        s3,
        ecr,
        state_file,
    )

    assert not cloudformation.exists
    assert s3.deleted == [
        {"Key": "package.zip", "VersionId": "v1"},
        {"Key": "old.zip", "VersionId": "v2"},
    ]
    assert ecr.deleted == [{"imageDigest": "sha256:abc"}]
    assert not state_file.exists()


def load_runtime_entrypoint(monkeypatch):
    runtime_api = ModuleType("bedrock_agentcore.runtime")

    class FakeApp:
        def entrypoint(self, function):
            return function

        def run(self):
            pass

    runtime_api.BedrockAgentCoreApp = FakeApp
    package = ModuleType("bedrock_agentcore")
    package.runtime = runtime_api
    monkeypatch.setitem(sys.modules, "bedrock_agentcore", package)
    monkeypatch.setitem(sys.modules, "bedrock_agentcore.runtime", runtime_api)
    # main.py sets WORKSHOP_POLICY_DIR to the rulebook copy that deploy.py makes beside it.
    # Set it here first, so monkeypatch removes it after the test and a fresh clone,
    # which has no such copy, still finds the repository's rulebooks in later tests.
    monkeypatch.setenv(
        "WORKSHOP_POLICY_DIR", str(Path(__file__).resolve().parents[1] / "policies")
    )
    path = (
        Path(__file__).resolve().parents[1]
        / "05_cloud"
        / "app"
        / "campushelpdesk"
        / "main.py"
    )
    spec = importlib.util.spec_from_file_location("workshop_runtime_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_entrypoint_returns_short_error_for_failed_request(monkeypatch):
    module = load_runtime_entrypoint(monkeypatch)
    monkeypatch.setattr(module, "configure_console_encoding", lambda: None)

    def fail_dependencies():
        raise RuntimeError("Details that should stay in runtime logs.")

    monkeypatch.setattr(module, "runtime_dependencies", fail_dependencies)

    result = list(module.invoke({"question": "Am I eligible?"}, None))

    assert result == [
        {"error": "The request could not be completed. Check the runtime logs."}
    ]


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        ({}, "question is required and must be non-empty."),
        ({"question": "Am I eligible?", "student_id": "STU-10"},
         "student_id must match STU-####, such as STU-1047."),
    ],
)
def test_runtime_entrypoint_rejects_invalid_input_before_dependencies(
    monkeypatch,
    payload,
    expected_error,
):
    module = load_runtime_entrypoint(monkeypatch)
    monkeypatch.setattr(module, "configure_console_encoding", lambda: None)
    monkeypatch.setattr(
        module,
        "runtime_dependencies",
        lambda: pytest.fail("Invalid input must not reach guardrail dependencies."),
    )

    assert list(module.invoke(payload, None)) == [{"error": expected_error}]


def test_runtime_dependencies_use_deployed_env_not_cloudformation(monkeypatch):
    import boto3

    module = load_runtime_entrypoint(monkeypatch)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("STATE_TABLE_NAME", "CampusHelpdeskState")
    monkeypatch.setenv("GUARDRAIL_ARN", "guardrail-arn")
    monkeypatch.setenv("GUARDRAIL_VERSION", "1")
    calls = []

    monkeypatch.setattr(
        boto3,
        "client",
        lambda service, region_name: calls.append((service, region_name)) or service,
    )
    monkeypatch.setattr(
        module,
        "DynamoDBStateStore",
        lambda client, table_name: (client, table_name),
    )
    monkeypatch.setattr(
        module,
        "GuardrailDoor",
        lambda client, guardrail_arn, guardrail_version: (
            client,
            guardrail_arn,
            guardrail_version,
        ),
    )

    state_store, guardrail = module.runtime_dependencies()

    assert calls == [
        ("dynamodb", "us-east-1"),
        ("bedrock-runtime", "us-east-1"),
    ]
    assert state_store == ("dynamodb", "CampusHelpdeskState")
    assert guardrail == ("bedrock-runtime", "guardrail-arn", "1")


def test_agentcore_output_hides_the_account_number(monkeypatch, capsys, tmp_path):
    import aws_resources

    monkeypatch.setattr(
        aws_resources,
        "find_agentcore",
        lambda: [sys.executable, "-c", "print('verifying AWS account 123456789012'); print('deployed')"],
    )

    aws_resources.run_agentcore(["deploy"], tmp_path, hide="123456789012")

    shown = capsys.readouterr().out
    assert "123456789012" not in shown
    assert "verifying AWS account ************" in shown
    assert "deployed" in shown


def test_deploy_prints_no_account_number(monkeypatch, capsys):
    monkeypatch.setattr(
        deploy,
        "run_aws",
        lambda arguments, capture_output=False: SimpleNamespace(
            stdout=json.dumps({"Account": "123456789012", "Arn": "arn:aws:iam::123456789012:user/me"})
        ),
    )
    passed = {}
    monkeypatch.setattr(deploy, "ensure_transaction_search", lambda: None)
    monkeypatch.setattr(deploy, "stage_runtime_files", lambda: None)
    monkeypatch.setattr(deploy, "deploy_foundation", lambda *arguments: None)
    monkeypatch.setattr(
        deploy,
        "foundation_outputs",
        lambda: {"RuntimeRoleArn": "role", "GuardrailArn": "guardrail", "GuardrailVersion": "1"},
    )
    monkeypatch.setattr(deploy, "deploy_runtime", lambda *arguments, **options: passed.update(options))

    deploy.main()

    shown = capsys.readouterr().out
    assert "123456789012" not in shown
    assert "AWS sign-in works." in shown
    assert passed == {"account_id": "123456789012"}


ROUTE = "Route: Orchestrator -> Communication"


def fake_answer(question, student_id, new_session=False, on_line=None):
    return {"reply": "Answer.", "route": ROUTE, "trace": f"[Orchestrator] {ROUTE}\n"}


def test_ask_chat_asks_for_an_id_and_a_question_each_time(monkeypatch, capsys):
    calls = []

    def answer(question, student_id, new_session=False, on_line=None):
        calls.append((question, student_id, new_session))
        return fake_answer(question, student_id)

    monkeypatch.setattr(ask, "invoke_runtime", answer)
    typed = iter(["", "First", " stu-5259 ", "Second", "STU-12", "", "Third", "", ""])
    monkeypatch.setattr("builtins.input", lambda: next(typed))

    assert ask.chat("STU-1047", new_session=True) == 0

    assert calls == [
        ("First", "STU-1047", True),
        ("Second", "STU-5259", False),
        ("Third", "STU-5259", False),
    ]
    assert "Student IDs look like STU-1047" in capsys.readouterr().out


def test_ask_shows_the_runtime_refusal_not_a_missing_field(monkeypatch, tmp_path, capsys):
    class Runtime:
        def invoke_agent_runtime(self, **kwargs):
            return {"statusCode": 200, "response": BytesIO(b'{"error": "student_id must match STU-####."}')}

    monkeypatch.setattr(ask, "SESSION_ID_PATH", tmp_path / "session")
    monkeypatch.setattr(ask, "find_ready_runtime", lambda: "runtime-arn")
    monkeypatch.setattr(ask, "aws_client", lambda name, config=None: Runtime())

    assert ask.ask_once("Question", "STU-1047") == 1
    assert capsys.readouterr().out.splitlines()[-1] == "[Runtime] Error: student_id must match STU-####."


def test_ask_prints_the_whole_trace_from_a_runtime_that_does_not_stream(monkeypatch, capsys):
    monkeypatch.setattr(ask, "invoke_runtime", fake_answer)

    assert ask.ask_once("Question", "STU-1047") == 0
    out = ask.ANSI_ESCAPE.sub("", capsys.readouterr().out).splitlines()
    assert out[1] == f"[Orchestrator] {ROUTE}"
    assert out[2].startswith("[Cloud] The team answered in ")


def test_ask_prints_streamed_lines_once(monkeypatch, capsys):
    def streaming(question, student_id, new_session=False, on_line=None):
        on_line("[Records] Saved.")
        on_line(f"[Orchestrator] {ROUTE}")
        return {"reply": "Answer.", "route": ROUTE, "trace": f"[Records] Saved.\n[Orchestrator] {ROUTE}\n"}

    monkeypatch.setattr(ask, "invoke_runtime", streaming)

    assert ask.ask_once("Question", "STU-1047") == 0
    out = ask.ANSI_ESCAPE.sub("", capsys.readouterr().out).splitlines()
    assert out[1:3] == ["[Records] Saved.", f"[Orchestrator] {ROUTE}"]
    assert len(out) == 4


def test_ask_reads_server_sent_events_as_they_come(monkeypatch, tmp_path):
    class Body:
        def iter_lines(self, chunk_size):
            assert chunk_size == 1
            yield b'data: {"line": "[Records] Saved."}'
            yield b""
            yield b'data: {"reply": "Answer.", "route": "Route: R", "trace": "[Orchestrator] Route: R"}'

    class Runtime:
        def invoke_agent_runtime(self, **kwargs):
            return {"statusCode": 200, "contentType": "text/event-stream", "response": Body()}

    monkeypatch.setattr(ask, "SESSION_ID_PATH", tmp_path / "session")
    monkeypatch.setattr(ask, "find_ready_runtime", lambda: "runtime-arn")
    monkeypatch.setattr(ask, "aws_client", lambda name, config=None: Runtime())
    seen = []

    result = ask.invoke_runtime("Question", "STU-1047", on_line=seen.append)

    assert seen == ["[Records] Saved."]
    assert result["route"] == "Route: R"


class AllowAll:
    def check(self, source, text):
        return GuardrailDecision(True, text)


def test_stream_sends_each_line_while_the_team_is_still_working():
    import threading

    first_line_seen = threading.Event()

    def run_team(*args):
        emit("User", "Question: A normal question")
        emit("Records", "STU-1047 has a record.")
        assert first_line_seen.wait(5), "the first lines were not sent while the team worked"
        emit("Policy", "The policy allows this.")
        emit("Communication", "Student reply: Yes.")
        route = "Route: Orchestrator -> Records -> Policy -> Communication"
        emit("Orchestrator", route)
        return TeamRunResult("Yes.", ("Records", "Policy", "Communication"), route)

    events = stream_cloud_request("A normal question", "STU-1047", InMemoryStateStore(), AllowAll(), run_team)
    lines = []
    for event in events:
        if "line" in event:
            lines.append(re.sub(r"\x1b\[[0-9;]*m", "", event["line"]))
            if lines[-1].startswith("[Records]"):
                first_line_seen.set()
        else:
            final = event

    assert lines == [
        "[User] Question: A normal question",
        "[Records] STU-1047 has a record.",
        "[Policy] The policy allows this.",
        "[Communication] Student reply: Yes.",
        "[Orchestrator] Route: Orchestrator -> Records -> Policy -> Communication",
    ]
    assert final["reply"] == "Yes."
    assert final["route"] == "Route: Orchestrator -> Records -> Policy -> Communication"


def test_stream_never_sends_a_reply_the_output_guardrail_blocks():
    class BlockOutput:
        def check(self, source, text):
            if source == "OUTPUT":
                return GuardrailDecision(False, "I can't provide that content.")
            return GuardrailDecision(True, text)

    def run_team(*args):
        emit("User", "Question: A normal question")
        emit("User", "Student ID: STU-1047")
        emit("Records", "STU-1047 has a record.")
        emit("Communication", "Student reply: unsafe answer")
        route = "Route: Orchestrator -> Communication"
        emit("Orchestrator", route)
        return TeamRunResult("unsafe answer", ("Communication",), route)

    events = list(stream_cloud_request("A normal question", "STU-1047", InMemoryStateStore(), BlockOutput(), run_team))
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", e["line"]) for e in events if "line" in e]

    assert not any("unsafe answer" in line for line in lines)
    assert lines[-2:] == [
        "[Guardrail] Output blocked: I can't provide that content.",
        "[Orchestrator] Route: Orchestrator -> Communication",
    ]
    assert events[-1]["reply"] == "I can't provide that content."


def test_stream_raises_a_team_failure_in_the_callers_thread():
    def run_team(*args):
        raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="model unavailable"):
        list(stream_cloud_request("A normal question", "STU-1047", InMemoryStateStore(), AllowAll(), run_team))


def test_runtime_entrypoint_starts_its_server_when_run():
    """AgentCore runs main.py; without app.run() the container exits and the deploy rolls back
    ("The agent must remain running and respond to health requests")."""
    import ast

    path = Path(__file__).resolve().parents[1] / "05_cloud" / "app" / "campushelpdesk" / "main.py"
    last = ast.parse(path.read_text(encoding="utf-8")).body[-1]
    assert ast.unparse(last) == "if __name__ == '__main__':\n    app.run()"
