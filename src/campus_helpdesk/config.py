import os

from strands.models import BedrockModel
from strands.models.ollama import OllamaModel


def make_model() -> BedrockModel | OllamaModel:
    provider = os.getenv("WORKSHOP_PROVIDER", "bedrock").strip().lower()

    if provider == "bedrock":
        return BedrockModel(
            model_id=os.getenv(
                "BEDROCK_MODEL_ID",
                "us.anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            region_name=os.getenv(
                "AWS_DEFAULT_REGION",
                os.getenv("AWS_REGION", "us-east-1"),
            ),
            temperature=0.0,
        )

    if provider == "ollama":
        return OllamaModel(
            host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
            model_id=os.getenv("OLLAMA_MODEL_ID", "qwen2.5:3b"),
            temperature=0.0,
        )

    raise ValueError("WORKSHOP_PROVIDER must be 'bedrock' or 'ollama'.")
