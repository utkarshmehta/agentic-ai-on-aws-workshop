import hashlib
import json
from pathlib import Path
from typing import Any

STATE_FILE = Path(__file__).resolve().parent / ".demo-shared-settings.json"


def empty_state() -> dict[str, Any]:
    return {
        "bootstrap_stack_created": False,
        "previous_trace_destination": None,
        "created_resource_policies": {},
    }


def load_state(path: Path = STATE_FILE) -> dict[str, Any]:
    if not path.exists():
        return empty_state()
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError(f"Invalid shared-settings state file: {path}")
    defaults = empty_state()
    defaults.update(state)
    if not isinstance(defaults["created_resource_policies"], dict):
        raise ValueError(f"Invalid resource-policy state in {path}")
    return defaults


def save_state(state: dict[str, Any], path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def policy_fingerprint(policy_document: str | dict[str, Any]) -> str:
    document = (
        json.loads(policy_document)
        if isinstance(policy_document, str)
        else policy_document
    )
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
