from campus_helpdesk import config


def test_ergo_model_does_not_receive_unsupported_temperature(monkeypatch):
    captured = {}

    class FakeBedrockModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(config, "BedrockModel", FakeBedrockModel)
    monkeypatch.setenv("WORKSHOP_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "us.amazon.ergo-1.0")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    config.make_model()

    assert captured == {
        "model_id": "us.amazon.ergo-1.0",
        "region_name": "us-east-1",
    }


def test_other_bedrock_models_keep_temperature_zero(monkeypatch):
    captured = {}

    class FakeBedrockModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(config, "BedrockModel", FakeBedrockModel)
    monkeypatch.setenv("WORKSHOP_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "us.amazon.nova-pro-v1:0")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    config.make_model()

    assert captured == {
        "model_id": "us.amazon.nova-pro-v1:0",
        "region_name": "us-east-1",
        "temperature": 0.0,
    }
