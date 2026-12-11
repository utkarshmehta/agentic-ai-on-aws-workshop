import pytest

from campus_helpdesk import QUESTION, STUDENT_RECORDS
from campus_helpdesk.config import make_model
from campus_helpdesk.demo import (
    configure_console_encoding,
    get_user_message,
    make_user_message,
    read_demo_input,
)
from campus_helpdesk.prompts import SYSTEM_PROMPT
from campus_helpdesk.tools import (
    get_student_record,
    search_policies,
    search_rulebooks_parallel,
)
from strands.models import BedrockModel
from strands.models.ollama import OllamaModel


def test_sample_record_matches_the_workshop_example():
    assert QUESTION == "Am I eligible for next week's placement drive?"
    assert len(STUDENT_RECORDS) == 5
    assert STUDENT_RECORDS["STU-1047"] == {
        "student_id": "STU-1047",
        "first_name": "Aarav",
        "branch": "Computer Science",
        "year": "3rd year",
        "attendance_percentage": 86,
        "cgpa": 7.4,
        "active_backlogs": 0,
    }


@pytest.mark.parametrize(
    ("student_id", "cgpa", "backlogs"),
    [
        ("STU-1047", 7.4, 0),
        ("STU-2083", 6.8, 0),
        ("STU-3112", 7.0, 0),
        ("STU-5259", 8.2, 1),
        ("STU-6721", 7.6, 0),
    ],
)
def test_each_fictional_record_has_demo_details(student_id, cgpa, backlogs):
    record = STUDENT_RECORDS[student_id]

    assert record["first_name"]
    assert record["branch"]
    assert record["year"]
    assert 0 <= record["attendance_percentage"] <= 100
    assert record["cgpa"] == cgpa
    assert record["active_backlogs"] == backlogs


def test_record_tool_returns_the_sample_values(capsys):
    result = get_student_record("STU-1047")

    assert "Aarav is in 3rd year of Computer Science" in result
    assert "attendance: 86%" in result
    assert "CGPA: 7.4; active backlogs: 0." in result
    assert "Tool call: get_student_record" in capsys.readouterr().out


def test_record_tool_reports_unknown_ids(capsys):
    assert get_student_record("STU-9999") == "No student record found for STU-9999."
    assert "Tool result: No student record found" in capsys.readouterr().out


def test_tool_descriptions_explain_when_to_call_and_what_is_returned():
    record_description = get_student_record.tool_spec["description"].lower()
    policy_description = search_policies.tool_spec["description"].lower()

    for field in ("name", "branch", "year", "attendance", "cgpa", "backlog"):
        assert field in record_description
    for topic in ("placement", "academics", "hostel", "rule"):
        assert topic in policy_description
    assert "fictional" not in record_description
    assert "sample" not in record_description


def test_policy_search_finds_each_rulebook(capsys):
    placement = search_policies("placement drive eligibility CGPA backlogs")
    academics = search_policies("attendance sit exam")
    hostel = search_policies("hostel deposit refund move-in")

    assert "Minimum CGPA: 7.0" in placement
    assert "Register by Friday at 5 pm." in placement
    assert "75% attendance" in academics
    assert "80% deposit refund" in hostel
    for policy in (placement, academics, hostel):
        assert sum(line.startswith("- ") for line in policy.splitlines()) >= 4
    assert "Tool call: search_policies" in capsys.readouterr().out


def test_policy_search_reports_no_match(capsys):
    assert search_policies("volcano") == "No matching policy was found."
    assert "Tool result: No matching policy was found." in capsys.readouterr().out


def test_policy_search_can_use_the_runtime_rulebook_directory(monkeypatch, tmp_path):
    (tmp_path / "demo.md").write_text(
        "# Demo\n- Workshop-only sample rule.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WORKSHOP_POLICY_DIR", str(tmp_path))

    result = search_rulebooks_parallel("workshop sample")

    assert "demo.md:" in result
    assert "Workshop-only sample rule." in result


def test_cli_input_defaults_to_the_placement_example():
    assert read_demo_input([]) == (
        "STU-1047",
        "Am I eligible for next week's placement drive?",
    )


def test_cli_input_accepts_student_id_and_question():
    assert read_demo_input(
        [
            "--student-id",
            "STU-6721",
            "--question",
            "Can I sit for exams with 72% attendance?",
        ]
    ) == ("STU-6721", "Can I sit for exams with 72% attendance?")


def test_student_id_is_part_of_the_user_message_not_system_prompt():
    assert make_user_message("Can I sit for exams?", "STU-6721") == (
        "Can I sit for exams?\nMy student ID is STU-6721."
    )


def test_get_user_message_prints_question_and_student_id(capsys):
    message = get_user_message(
        ["--student-id", "STU-2083", "--question", "Am I eligible?"]
    )
    output = capsys.readouterr().out

    assert message == "Am I eligible?\nMy student ID is STU-2083."
    assert "Question: Am I eligible?" in output
    assert "Student ID: STU-2083" in output


def test_console_streams_are_configured_for_utf8_with_replacement(monkeypatch):
    class FakeStream:
        def __init__(self):
            self.options = None

        def reconfigure(self, *, encoding, errors):
            self.options = (encoding, errors)

    stdout = FakeStream()
    stderr = FakeStream()
    monkeypatch.setattr("campus_helpdesk.demo.sys.stdout", stdout)
    monkeypatch.setattr("campus_helpdesk.demo.sys.stderr", stderr)

    configure_console_encoding()

    assert stdout.options == ("utf-8", "replace")
    assert stderr.options == ("utf-8", "replace")


def test_get_user_message_configures_console_before_printing(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "campus_helpdesk.demo.configure_console_encoding",
        lambda: calls.append("configured"),
    )

    get_user_message([])

    assert calls == ["configured"]


def test_brain_prompt_requires_supported_plain_text_answers():
    assert "Use only facts returned by your tools" in SYSTEM_PROMPT
    assert "do not add dates, deadlines, exceptions, or advice" in SYSTEM_PROMPT
    assert "no tables, bold or heading markers, or emoji" in SYSTEM_PROMPT
    assert "short hyphen lists are fine" in SYSTEM_PROMPT


def test_bedrock_is_the_default_provider(monkeypatch):
    monkeypatch.delenv("WORKSHOP_PROVIDER", raising=False)
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")

    model = make_model()

    assert isinstance(model, BedrockModel)
    assert model.config["model_id"] == "us.amazon.ergo-1.0"
    assert "temperature" not in model.config


def test_ollama_can_be_selected_without_aws(monkeypatch):
    monkeypatch.setenv("WORKSHOP_PROVIDER", "ollama")

    model = make_model()

    assert isinstance(model, OllamaModel)
    assert model.config["temperature"] == 0.0


def test_unknown_provider_has_a_clear_error(monkeypatch):
    monkeypatch.setenv("WORKSHOP_PROVIDER", "not-a-provider")

    with pytest.raises(ValueError, match="WORKSHOP_PROVIDER"):
        make_model()
