"""
Rule-based hospital triage system.

Classifies patient symptoms into urgency levels and recommends departments.
"""

from dataclasses import dataclass
from typing import List, Literal, Tuple

UrgencyLevel = Literal["emergency", "urgent", "routine"]
Department = Literal[
    "Cardiology",
    "Neurology",
    "Gastroenterology",
    "General Medicine",
    "ENT",
]


@dataclass
class TriageResult:
    urgency: UrgencyLevel
    department: Department


# Emergency: immediate life threat
EMERGENCY_PATTERNS = [
    "chest pain",
    "chest tightness",
    "breathing difficulty",
    "shortness of breath",
    "can't breathe",
    "unconscious",
    "unresponsive",
    "stroke",
    "facial droop",
    "arm weakness",
    "speech difficulty",
    "slurred speech",
    "sudden severe headache",
    "severe bleeding",
]

# Urgent: needs same-day care
URGENT_PATTERNS = [
    "high fever",
    "fever for more than 5 days",
    "fever over 5 days",
    "fever > 5 days",
    "persistent vomiting",
    "vomiting for days",
    "severe headache",
    "migraine",
]

# Department mapping by symptom pattern
DEPARTMENT_RULES: List[Tuple[List[str], Department]] = [
    (["chest pain", "chest tightness", "heart", "palpitations"], "Cardiology"),
    (
        [
            "stroke",
            "facial droop",
            "arm weakness",
            "speech difficulty",
            "slurred speech",
            "seizure",
            "numbness",
            "paralysis",
            "migraine",
        ],
        "Neurology",
    ),
    (
        [
            "vomiting",
            "nausea",
            "abdominal pain",
            "stomach pain",
            "diarrhea",
            "digestive",
        ],
        "Gastroenterology",
    ),
    (
        [
            "ear",
            "nose",
            "throat",
            "sinus",
            "hearing",
            "tonsil",
        ],
        "ENT",
    ),
]


def triage(symptoms: str) -> TriageResult:
    """
    Classify symptoms and return urgency level and recommended department.

    Args:
        symptoms: Free-text description of patient symptoms.

    Returns:
        TriageResult with urgency (emergency/urgent/routine) and department.
    """
    text = symptoms.lower().strip()

    # 1. Check emergency
    for pattern in EMERGENCY_PATTERNS:
        if pattern in text:
            department = _match_department(text)
            return TriageResult(urgency="emergency", department=department)

    # 2. Check urgent
    for pattern in URGENT_PATTERNS:
        if pattern in text:
            department = _match_department(text)
            return TriageResult(urgency="urgent", department=department)

    # 3. Routine
    department = _match_department(text)
    return TriageResult(urgency="routine", department=department)


def _match_department(text: str) -> Department:
    """Match symptom text to recommended department."""
    for patterns, dept in DEPARTMENT_RULES:
        for p in patterns:
            if p in text:
                return dept
    return "General Medicine"
