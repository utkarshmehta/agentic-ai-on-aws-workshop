import argparse

from campus_helpdesk import QUESTION


def read_demo_input(argv: list[str] | None = None) -> tuple[str, str]:
    parser = argparse.ArgumentParser(description="Ask the campus helpdesk.")
    parser.add_argument("--student-id", default="STU-1047")
    parser.add_argument("--question", default=QUESTION)
    args = parser.parse_args(argv)
    return args.student_id, args.question


def make_user_message(question: str, student_id: str) -> str:
    return f"{question}\nMy student ID is {student_id}."


def get_user_message(argv: list[str] | None = None) -> str:
    student_id, question = read_demo_input(argv)
    print(f"Question: {question}")
    print(f"Student ID: {student_id}")
    return make_user_message(question, student_id)
