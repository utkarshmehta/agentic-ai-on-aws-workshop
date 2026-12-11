import argparse

from campus_helpdesk import QUESTION
from campus_helpdesk.demo import configure_console_encoding
from campus_helpdesk.team import Orchestrator, emit


def main(argv: list[str] | None = None) -> None:
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Run the campus helpdesk team.")
    parser.add_argument("--student-id", default="STU-1047")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args(argv)
    team = Orchestrator()

    if args.chat:
        emit("Orchestrator", "Chat is ready. Enter an empty question to finish.")
        while True:
            emit("User", "Your question:")
            try:
                question = input().strip()
            except EOFError:
                break
            if not question:
                break
            team.handle(question, args.student_id)
    else:
        team.handle(args.question, args.student_id)


if __name__ == "__main__":
    main()
