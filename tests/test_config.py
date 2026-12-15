import asyncio
import http.server
import threading
import time

import boto3
import pytest
from botocore.config import Config
from botocore.exceptions import EndpointConnectionError
from urllib3.exceptions import ReadTimeoutError

from campus_helpdesk import config


def make_model_settings(monkeypatch, model_id):
    captured = {}

    class FakeBedrockModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(config, "RetryingBedrockModel", FakeBedrockModel)
    monkeypatch.setenv("WORKSHOP_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", model_id)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    config.make_model()

    return captured


def test_ergo_model_does_not_receive_unsupported_temperature(monkeypatch):
    captured = make_model_settings(monkeypatch, "us.amazon.ergo-1.0")
    captured.pop("boto_client_config")

    assert captured == {
        "model_id": "us.amazon.ergo-1.0",
        "region_name": "us-east-1",
    }


def test_other_bedrock_models_keep_temperature_zero(monkeypatch):
    captured = make_model_settings(monkeypatch, "us.amazon.nova-pro-v1:0")
    captured.pop("boto_client_config")

    assert captured == {
        "model_id": "us.amazon.nova-pro-v1:0",
        "region_name": "us-east-1",
        "temperature": 0.0,
    }


def test_a_reply_silent_for_20_seconds_counts_as_stalled(monkeypatch):
    client_config = make_model_settings(monkeypatch, "us.amazon.ergo-1.0")["boto_client_config"]

    assert client_config.read_timeout == 20
    assert client_config.connect_timeout == 10


def collect(model):
    async def run():
        return [event async for event in model.stream([{"role": "user", "content": [{"text": "hi"}]}])]

    return asyncio.run(run())


def fake_parent_stream(monkeypatch, attempts):
    """Replaces Strands' own stream with one that plays each attempt's events, then its error."""
    calls = []

    async def stream(self, *args, **kwargs):
        events, error = attempts[len(calls)]
        calls.append(kwargs)
        for event in events:
            yield event
        if error is not None:
            raise error

    monkeypatch.setattr(config.BedrockModel, "stream", stream)
    return calls


def a_model():
    return config.RetryingBedrockModel(model_id="us.amazon.ergo-1.0", region_name="us-east-1")


def test_a_stalled_reply_is_asked_for_again_and_its_partial_part_is_dropped(monkeypatch):
    stall = ReadTimeoutError(None, None, "Read timed out.")
    calls = fake_parent_stream(monkeypatch, [(["partial"], stall), (["whole", "reply"], None)])

    assert collect(a_model()) == ["whole", "reply"]
    assert len(calls) == 2


def test_a_dropped_connection_is_asked_for_again(monkeypatch):
    dropped = EndpointConnectionError(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com")
    calls = fake_parent_stream(monkeypatch, [([], dropped), (["reply"], None)])

    assert collect(a_model()) == ["reply"]
    assert len(calls) == 2


def test_the_run_stops_after_three_stalled_attempts(monkeypatch):
    stall = ReadTimeoutError(None, None, "Read timed out.")
    calls = fake_parent_stream(monkeypatch, [(["partial"], stall)] * 3)

    with pytest.raises(ReadTimeoutError):
        collect(a_model())
    assert len(calls) == config.NETWORK_ATTEMPTS == 3


def test_other_errors_are_not_asked_for_again(monkeypatch):
    calls = fake_parent_stream(monkeypatch, [([], ValueError("bad request")), (["reply"], None)])

    with pytest.raises(ValueError):
        collect(a_model())
    assert len(calls) == 1


def test_a_real_stalled_stream_is_asked_for_again_until_the_attempts_run_out():
    """Against a local server that starts each reply and then sends nothing, with fake credentials."""
    requests = []

    class StallingHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.amazon.eventstream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.flush()
            time.sleep(1.5)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StallingHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        model = config.RetryingBedrockModel(
            model_id="us.amazon.ergo-1.0",
            boto_session=boto3.Session(
                aws_access_key_id="fake", aws_secret_access_key="fake", region_name="us-east-1"
            ),
            endpoint_url=f"http://127.0.0.1:{server.server_port}",
            boto_client_config=Config(read_timeout=0.3, retries={"total_max_attempts": 1}),
        )
        with pytest.raises(ReadTimeoutError):
            collect(model)
    finally:
        server.shutdown()

    assert requests == ["/model/us.amazon.ergo-1.0/converse-stream"] * 3
