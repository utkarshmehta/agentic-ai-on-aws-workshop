from copy import deepcopy
from dataclasses import dataclass
from threading import RLock
from typing import Mapping, Protocol


class StateConflictError(RuntimeError):
    """Raised when a state update uses an out-of-date version."""


@dataclass(frozen=True)
class StateSnapshot:
    request_id: str
    version: int
    values: dict[str, object]


class StateStore(Protocol):
    def create(self, request_id: str, values: Mapping[str, object]) -> StateSnapshot: ...

    def read(self, request_id: str) -> StateSnapshot: ...

    def update(
        self,
        request_id: str,
        expected_version: int,
        changes: Mapping[str, object],
    ) -> StateSnapshot: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        self._records: dict[str, StateSnapshot] = {}
        self._lock = RLock()

    def create(self, request_id: str, values: Mapping[str, object]) -> StateSnapshot:
        with self._lock:
            if request_id in self._records:
                raise KeyError(f"Request state already exists: {request_id}")
            record = StateSnapshot(request_id, 0, deepcopy(dict(values)))
            self._records[request_id] = record
            return self._copy(record)

    def read(self, request_id: str) -> StateSnapshot:
        with self._lock:
            try:
                return self._copy(self._records[request_id])
            except KeyError:
                raise KeyError(f"Request state not found: {request_id}") from None

    def update(
        self,
        request_id: str,
        expected_version: int,
        changes: Mapping[str, object],
    ) -> StateSnapshot:
        with self._lock:
            try:
                current = self._records[request_id]
            except KeyError:
                raise KeyError(f"Request state not found: {request_id}") from None

            if current.version != expected_version:
                raise StateConflictError(
                    f"Request {request_id} is at version {current.version}, "
                    f"not {expected_version}."
                )

            values = deepcopy(current.values)
            values.update(deepcopy(dict(changes)))
            updated = StateSnapshot(request_id, current.version + 1, values)
            self._records[request_id] = updated
            return self._copy(updated)

    @staticmethod
    def _copy(record: StateSnapshot) -> StateSnapshot:
        return StateSnapshot(record.request_id, record.version, deepcopy(record.values))
