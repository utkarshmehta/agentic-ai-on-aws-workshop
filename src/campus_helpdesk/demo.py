import argparse
import sys

from campus_helpdesk import QUESTION


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")


def read_demo_input(argv: list[str] | None = None) -> tuple[str, str]:
    parser = argparse.ArgumentParser(description="Ask the campus helpdesk.")
    parser.add_argument("--student-id", default="STU-1047")
    parser.add_argument("--question", default=QUESTION)
    args = parser.parse_args(argv)
    return args.student_id, args.question


def make_user_message(question: str, student_id: str) -> str:
    return f"{question}\nMy student ID is {student_id}."


def get_user_message(argv: list[str] | None = None) -> str:
    configure_console_encoding()
    student_id, question = read_demo_input(argv)
    print(f"Question: {question}")
    print(f"Student ID: {student_id}")
    return make_user_message(question, student_id)
