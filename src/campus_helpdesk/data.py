"""Fictional workshop records; they contain no real student data."""

from typing import TypedDict


QUESTION = "Am I eligible for next week's placement drive?"


class StudentRecord(TypedDict):
    student_id: str
    first_name: str
    branch: str
    year: str
    attendance_percentage: int
    cgpa: float
    active_backlogs: int


STUDENT_RECORDS: dict[str, StudentRecord] = {
    "STU-1047": {
        "student_id": "STU-1047",
        "first_name": "Aarav",
        "branch": "Computer Science",
        "year": "3rd year",
        "attendance_percentage": 86,
        "cgpa": 7.4,
        "active_backlogs": 0,
    },
    "STU-2083": {
        "student_id": "STU-2083",
        "first_name": "Asha",
        "branch": "Computer Science",
        "year": "2nd year",
        "attendance_percentage": 81,
        "cgpa": 6.8,
        "active_backlogs": 0,
    },
    "STU-3112": {
        "student_id": "STU-3112",
        "first_name": "Rohan",
        "branch": "Electronics",
        "year": "4th year",
        "attendance_percentage": 74,
        "cgpa": 7.0,
        "active_backlogs": 0,
    },
    "STU-5259": {
        "student_id": "STU-5259",
        "first_name": "Meera",
        "branch": "Information Technology",
        "year": "3rd year",
        "attendance_percentage": 91,
        "cgpa": 8.2,
        "active_backlogs": 1,
    },
    "STU-6721": {
        "student_id": "STU-6721",
        "first_name": "Kabir",
        "branch": "Mechanical Engineering",
        "year": "4th year",
        "attendance_percentage": 72,
        "cgpa": 7.6,
        "active_backlogs": 0,
    },
}
