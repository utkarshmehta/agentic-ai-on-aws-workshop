import logging
import os
from collections.abc import AsyncGenerator
from typing import Any

from botocore.config import Config
from botocore.exceptions import ConnectionError as BotocoreConnectionError
from botocore.exceptions import HTTPClientError
from strands.models import BedrockModel
from strands.models.ollama import OllamaModel
from urllib3.exceptions import ProtocolError, ReadTimeoutError


MODELS_WITHOUT_TEMPERATURE = {
    "global.amazon.ergo-1.0",
    "us.amazon.ergo-1.0",
}

# Bedrock starts these replies within a few seconds and then streams them without gaps, so a
# reply that sends nothing for this long has stalled on the network and is asked for again.
READ_TIMEOUT_SECONDS = 20
CONNECT_TIMEOUT_SECONDS = 10
NETWORK_ATTEMPTS = 3
# A stall partway through a reply raises urllib3's ReadTimeoutError; one before the reply starts
# raises botocore's; a dropped connection raises ProtocolError or botocore's ConnectionError.
NETWORK_ERRORS = (BotocoreConnectionError, HTTPClientError, ProtocolError, ReadTimeoutError)

logger = logging.getLogger(__name__)


class RetryingBedrockModel(BedrockModel):
    """A Bedrock model that asks again when a reply stalls or its connection drops.

    Strands retries only throttling, so a stalled stream would otherwise wait for the network or
    end the run. Each reply is collected whole and passed on only once it is complete, so a reply
    cut off partway is never seen twice. The agents print nothing while a reply streams in.
    """

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        for attempt in range(1, NETWORK_ATTEMPTS + 1):
            events = []
            try:
                async for event in super().stream(*args, **kwargs):
                    events.append(event)
            except NETWORK_ERRORS as error:
                if attempt == NETWORK_ATTEMPTS:
                    raise
                logger.warning(
                    "attempt=<%d>, error=<%s> | Bedrock reply was interrupted, asking again",
                    attempt,
                    type(error).__name__,
                )
                continue
            for event in events:
                yield event
            return


def make_model() -> BedrockModel | OllamaModel:
    provider = os.getenv("WORKSHOP_PROVIDER", "bedrock").strip().lower()

    if provider == "bedrock":
        model_id = os.getenv(
            "BEDROCK_MODEL_ID",
            "us.amazon.ergo-1.0",
        )
        region_name = os.getenv(
            "AWS_DEFAULT_REGION",
            os.getenv("AWS_REGION", "us-east-1"),
        )
        settings: dict[str, Any] = {
            "model_id": model_id,
            "region_name": region_name,
            "boto_client_config": Config(
                connect_timeout=CONNECT_TIMEOUT_SECONDS,
                read_timeout=READ_TIMEOUT_SECONDS,
            ),
        }
        if model_id not in MODELS_WITHOUT_TEMPERATURE:
            settings["temperature"] = 0.0
        return RetryingBedrockModel(**settings)

    if provider == "ollama":
        return OllamaModel(
            host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
            model_id=os.getenv("OLLAMA_MODEL_ID", "qwen2.5:3b"),
            temperature=0.0,
        )

    raise ValueError("WORKSHOP_PROVIDER must be 'bedrock' or 'ollama'.")
