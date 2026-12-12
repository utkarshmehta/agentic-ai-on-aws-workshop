import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_cloud"))
import trace


def test_normalize_trace_id_accepts_xray_and_w3c_ids():
    assert trace.normalize_trace_id("1-abcdef01-0123456789abcdef01234567") == (
        "1-abcdef01-0123456789abcdef01234567"
    )
    assert trace.normalize_trace_id("abcdef010123456789abcdef01234567") == (
        "1-abcdef01-0123456789abcdef01234567"
    )
    assert trace.normalize_trace_id("not-a-trace") is None


def test_latest_trace_id_uses_latest_span_event():
    class Logs:
        def describe_log_streams(self, **kwargs):
            assert kwargs["logGroupName"].endswith("runtime-id-DEFAULT")
            return {"logStreams": [{"logStreamName": "spans"}]}

        def get_log_events(self, **kwargs):
            assert kwargs["logStreamName"] == "spans"
            return {
                "events": [
                    {
                        "timestamp": 10,
                        "message": '{"traceId":"1-abcdef01-0123456789abcdef01234567"}',
                    },
                    {
                        "timestamp": 11,
                        "message": (
                            '{"resourceSpans":[{"scopeSpans":[{"spans":'
                            '[{"trace_id":"abcdef020123456789abcdef01234567"}]}]}]}'
                        ),
                    },
                ]
            }

    assert trace.latest_trace_id(
        Logs(), "/aws/bedrock-agentcore/runtimes/runtime-id-DEFAULT"
    ) == "1-abcdef02-0123456789abcdef01234567"


def test_render_trace_includes_tree_durations_and_partial_notice():
    trace_data = {
        "IsPartial": True,
        "Segments": [
            {
                "Document": (
                    '{"id":"root","name":"invoke_agent Orchestrator",'
                    '"start_time":1.0,"end_time":6.0,"subsegments":['
                    '{"id":"records","name":"invoke_agent Records",'
                    '"start_time":1.1,"end_time":4.0,"subsegments":['
                    '{"id":"tool","name":"execute_tool get_student_record",'
                    '"start_time":1.2,"end_time":1.5},'
                    '{"id":"model","name":"chat",'
                    '"start_time":2.0,"end_time":3.0,'
                    '"metadata":{"gen_ai":{"operation":{"name":"chat"}}}}]}]}'
                )
            }
        ],
    }

    rendered = trace.render_trace(trace_data, "1-abcdef01-0123456789abcdef01234567")

    assert "Partial trace: showing the spans received so far." in rendered
    assert "invoke_agent Orchestrator (5.00s)" in rendered
    assert "invoke_agent Records (2.90s)" in rendered
    assert "execute_tool get_student_record (0.30s)" in rendered
    assert "chat (1.00s)" in rendered
    assert rendered.index("invoke_agent Records") < rendered.index(
        "execute_tool get_student_record"
    )
    assert "Slowest step: [Orchestrator] invoke_agent Orchestrator (5.00s)" in rendered
    assert trace.COLORS["Records"] in rendered
