import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from strands import tool

from campus_helpdesk.data import STUDENT_RECORDS


POLICY_DIR = Path(__file__).resolve().parents[2] / "policies"
IGNORED_WORDS = {"a", "am", "and", "for", "i", "is", "me", "of", "the", "what"}


def student_record_text(student_id: str) -> str:
    record = STUDENT_RECORDS.get(student_id)
    if record is None:
        return f"No student record found for {student_id}."
    return (
        f"{record['first_name']} is in {record['year']} of "
        f"{record['branch']}; attendance: "
        f"{record['attendance_percentage']}%; CGPA: "
        f"{record['cgpa']:.1f}; active backlogs: "
        f"{record['active_backlogs']}."
    )


def _search_rulebook(path: Path, terms: set[str]) -> tuple[int, str, str] | None:
    text = path.read_text(encoding="utf-8")
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    score = len(terms & words)
    if not score:
        return None
    return score, path.name, text.strip()


def search_rulebooks_parallel(
    query: str,
    policy_dir: Path | None = None,
) -> str:
    if policy_dir is None:
        policy_dir = Path(os.getenv("WORKSHOP_POLICY_DIR", str(POLICY_DIR)))
    terms = set(re.findall(r"[a-z0-9]+", query.lower())) - IGNORED_WORDS
    paths = sorted(policy_dir.glob("*.md"))
    if not paths:
        return "No matching policy was found."

    with ThreadPoolExecutor(max_workers=len(paths)) as executor:
        results = list(executor.map(lambda path: _search_rulebook(path, terms), paths))

    matches = [result for result in results if result is not None]
    matches.sort(key=lambda match: (-match[0], match[1]))
    return "\n\n".join(f"{name}:\n{text}" for _, name, text in matches) or (
        "No matching policy was found."
    )


@tool
def get_student_record(student_id: str) -> str:
    """Look up a student's record when their personal details are needed.

    Returns the student's name, branch, year, attendance, CGPA, and active
    backlog count.

    Args:
        student_id: The student ID to look up.
    """
    print(f"\nTool call: get_student_record(student_id={student_id!r})")
    result = student_record_text(student_id)
    print(f"Tool result: {result}")
    return result


@tool
def search_policies(query: str) -> str:
    """Find college rules when a question depends on a campus policy.

    Searches the placement, academics, and hostel rulebooks and returns the
    matching rule text.

    Args:
        query: Topic or keywords describing the rule the student needs.
    """
    print(f"\nTool call: search_policies(query={query!r})")
    result = search_rulebooks_parallel(query)
    print(f"Tool result: {result}")
    return result
