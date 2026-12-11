import json
import re

import boto3
import pytest
from botocore.stub import Stubber

from campus_helpdesk.cloud_service import handle_cloud_request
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
    assert "unsafe answer" not in result.trace
    assert "Output blocked:" in result.trace
    assert "Route: Orchestrator -> Communication" in result.trace
