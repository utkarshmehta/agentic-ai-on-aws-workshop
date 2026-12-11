import argparse

from campus_helpdesk.demo import configure_console_encoding
from campus_helpdesk.team import Orchestrator, emit, route_summary

ROUTE_EXAMPLES = [
    (
        "Am I eligible for next week's placement drive?",
        ("Records", "Policy", "Eligibility", "Communication"),
    ),
    (
        "What is the hostel fee refund rule?",
        ("Policy", "Communication"),
    ),
    (
        "I scored 24/30, 26/30 and 18/20. What is my percentage?",
        ("Communication",),
    ),
]


def main() -> None:
    configure_console_encoding()
    argparse.ArgumentParser(
        description="Check the team agent's routes against workshop examples."
    ).parse_args()
    team = Orchestrator()
    all_match = True
    for question, expected in ROUTE_EXAMPLES:
        result = team.handle(question)
        expected_route = route_summary(expected)
        status = "MATCH" if result.worker_calls == expected else "CHECK"
        all_match = all_match and status == "MATCH"
        emit("Orchestrator", f"Expected: {expected_route}")
        emit("Orchestrator", f"Observed: {result.route}")
        emit("Orchestrator", f"Route check: {status}")
    if not all_match:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
