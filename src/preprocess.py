"""Standard preprocessing entry point for SmartScreen.

Re-exports text cleaning, PII/college redaction, skill extraction, and skill-gap helpers
from src.preprocessing and src.skills.
"""

from __future__ import annotations

from src.preprocessing import (
    clean_text,
    compute_skill_gap,
    extract_skills,
    get_skill_extractor_backend,
    group_skills,
    redact_pii,
)
from src.skills import ALIAS_TO_CANONICAL, SKILL_GROUPS, SKILL_TAXONOMY, get_skill_group

__all__ = [
    "ALIAS_TO_CANONICAL",
    "SKILL_GROUPS",
    "SKILL_TAXONOMY",
    "clean_text",
    "compute_skill_gap",
    "extract_skills",
    "get_skill_extractor_backend",
    "get_skill_group",
    "group_skills",
    "redact_pii",
]


if __name__ == "__main__":
    sample = (
        "Aarav Sharma | aarav@example.com | +91-9876543210\n"
        "Skills: Python, SQL, Machine Learning, Scikit-learn, PyTorch, Docker, CI/CD, Node.js\n"
        "Education: B.Tech CS, MNNIT Allahabad (2024)"
    )
    print("Skill Extractor Backend:", get_skill_extractor_backend())
    print("Cleaned Text:", clean_text(sample, redact_personal_info=True, redact_education=True))
    print("Extracted Skills:", extract_skills(sample))
