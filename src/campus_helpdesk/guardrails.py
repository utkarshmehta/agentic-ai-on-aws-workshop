from dataclasses import dataclass

from botocore.client import BaseClient


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    message: str


class GuardrailDoor:
    """Apply the workshop guardrail once at each side of the agent team."""

    def __init__(
        self,
        client: BaseClient,
        guardrail_id: str,
        guardrail_version: str,
    ) -> None:
        self.client = client
        self.guardrail_id = guardrail_id
        self.guardrail_version = guardrail_version

    def check(self, source: str, text: str) -> GuardrailDecision:
        if source not in {"INPUT", "OUTPUT"}:
            raise ValueError("Guardrail source must be INPUT or OUTPUT.")

        response = self.client.apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.guardrail_version,
            source=source,
            content=[{"text": {"text": text}}],
        )
        action = response.get("action")
        if action == "NONE":
            return GuardrailDecision(True, text)
        if action != "GUARDRAIL_INTERVENED":
            raise RuntimeError(f"Unexpected guardrail action: {action!r}")

        messages = [
            content["text"]
            for content in response.get("outputs", [])
            if isinstance(content, dict)
            and isinstance(content.get("text"), str)
        ]
        if not messages:
            raise RuntimeError("The guardrail intervened without a message.")
        return GuardrailDecision(False, "\n".join(messages))
