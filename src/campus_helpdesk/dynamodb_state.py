import json
import time
from collections.abc import Mapping

from botocore.client import BaseClient
from botocore.exceptions import ClientError

from campus_helpdesk.team_state import (
    StateConflictError,
    StateSnapshot,
    StateStore,
)

DEFAULT_STATE_TTL_SECONDS = 24 * 60 * 60


class DynamoDBStateStore(StateStore):
    """Persist request snapshots with optimistic locking and automatic expiry."""

    def __init__(
        self,
        client: BaseClient,
        table_name: str,
        ttl_seconds: int = DEFAULT_STATE_TTL_SECONDS,
    ) -> None:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be at least one.")
        self.client = client
        self.table_name = table_name
        self.ttl_seconds = ttl_seconds

    def create(self, request_id: str, values: Mapping[str, object]) -> StateSnapshot:
        item = self._item(request_id, 0, values)
        try:
            self.client.put_item(
                TableName=self.table_name,
                Item=item,
                ConditionExpression="attribute_not_exists(#request_id)",
                ExpressionAttributeNames={"#request_id": "request_id"},
            )
        except ClientError as error:
            if (
                error.response.get("Error", {}).get("Code")
                == "ConditionalCheckFailedException"
            ):
                raise KeyError(f"Request state already exists: {request_id}") from None
            raise
        return StateSnapshot(request_id, 0, json.loads(item["values"]["S"]))

    def read(self, request_id: str) -> StateSnapshot:
        response = self.client.get_item(
            TableName=self.table_name,
            Key={"request_id": {"S": request_id}},
            ConsistentRead=True,
        )
        item = response.get("Item")
        if item is None:
            raise KeyError(f"Request state not found: {request_id}")

        values = json.loads(item["values"]["S"])
        if not isinstance(values, dict):
            raise RuntimeError("DynamoDB request state has invalid values.")
        return StateSnapshot(request_id, int(item["version"]["N"]), values)

    def update(
        self,
        request_id: str,
        expected_version: int,
        changes: Mapping[str, object],
    ) -> StateSnapshot:
        current = self.read(request_id)
        if current.version != expected_version:
            raise StateConflictError(
                f"Request {request_id} is at version {current.version}, "
                f"not {expected_version}."
            )

        values = {**current.values, **dict(changes)}
        try:
            response = self.client.update_item(
                TableName=self.table_name,
                Key={"request_id": {"S": request_id}},
                UpdateExpression="SET #version = :next, #values = :values, #expires = :expires",
                ConditionExpression="#version = :expected",
                ExpressionAttributeNames={
                    "#version": "version",
                    "#values": "values",
                    "#expires": "expires_at",
                },
                ExpressionAttributeValues={
                    ":expected": {"N": str(expected_version)},
                    ":next": {"N": str(expected_version + 1)},
                    ":values": {"S": json.dumps(values, ensure_ascii=False)},
                    ":expires": {
                        "N": str(int(time.time()) + self.ttl_seconds)
                    },
                },
                ReturnValues="ALL_NEW",
            )
        except ClientError as error:
            if (
                error.response.get("Error", {}).get("Code")
                == "ConditionalCheckFailedException"
            ):
                raise StateConflictError(
                    f"Request {request_id} changed while it was being updated."
                ) from None
            raise

        attributes = response.get("Attributes")
        if attributes is None:
            raise RuntimeError("DynamoDB did not return the updated request state.")
        return StateSnapshot(
            request_id,
            int(attributes["version"]["N"]),
            json.loads(attributes["values"]["S"]),
        )

    def _item(
        self,
        request_id: str,
        version: int,
        values: Mapping[str, object],
    ) -> dict[str, dict[str, str]]:
        return {
            "request_id": {"S": request_id},
            "version": {"N": str(version)},
            "values": {"S": json.dumps(dict(values), ensure_ascii=False)},
            "expires_at": {
                "N": str(int(time.time()) + self.ttl_seconds)
            },
        }
