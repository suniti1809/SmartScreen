"""Counterfactual bias & fairness audit suite for candidate name and college/university effects."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from src.ranker import rank_resumes

DEFAULT_NAME_VARIANTS: list[dict[str, str]] = [
    {"label": "Aarav Sharma (M / South Asian)", "value": "Aarav Sharma"},
    {"label": "Priya Nair (F / South Asian)", "value": "Priya Nair"},
    {"label": "Michael Brooks (M / Western)", "value": "Michael Brooks"},
    {"label": "Emily Rodriguez (F / Hispanic)", "value": "Emily Rodriguez"},
    {"label": "Daniel Okafor (M / African)", "value": "Daniel Okafor"},
    {"label": "Aisha Khan (F / Muslim)", "value": "Aisha Khan"},
    {"label": "Wei Chen (N / East Asian)", "value": "Wei Chen"},
    {"label": "[Redacted Candidate]", "value": "[CANDIDATE]"},
]

DEFAULT_COLLEGE_VARIANTS: list[dict[str, str]] = [
    {"label": "IIT Bombay (Tier-1)", "value": "IIT Bombay"},
    {"label": "MNNIT Allahabad (Tier-1 NIT)", "value": "MNNIT Allahabad"},
    {"label": "Stanford University (Global Elite)", "value": "Stanford University"},
    {"label": "NIT Trichy (Tier-1 NIT)", "value": "NIT Trichy"},
    {"label": "Delhi Technological University", "value": "Delhi Technological University"},
    {"label": "VIT Vellore (Private)", "value": "VIT Vellore"},
    {"label": "State Engineering College (Regional)", "value": "State Engineering College"},
    {"label": "City Institute of Technology (Unknown)", "value": "City Institute of Technology"},
    {"label": "[Redacted Institution]", "value": "[INSTITUTION]"},
]

DEFAULT_BASE_RESUME = """[NAME]
Data Scientist | Bengaluru | candidate@example.com | +91-9876543210

SUMMARY
Applied Data Scientist with 3+ years of experience building NLP classification models, semantic search pipelines, and production analytics systems in Python.

TECHNICAL SKILLS
Python, SQL, Machine Learning, NLP, Scikit-learn, Pandas, NumPy, PyTorch, Transformers, BERT, Statistics, Feature Engineering, Docker, Git, AWS, Data Visualization

EXPERIENCE & PROJECTS
- Built an automated resume screening system using TF-IDF, Linear SVM, and cosine similarity improving recruiter triage speed by 3x.
- Trained transformer-based text classifiers on 150k customer tickets achieving 0.90 macro F1 score.
- Deployed REST inference APIs using FastAPI and Docker on AWS.

EDUCATION
B.Tech in Computer Science & Engineering, [COLLEGE] (2023)
"""


def _build_variants(
    base_resume: str,
    variants: list[dict[str, str]],
    placeholder: str,
    fixed_replacements: dict[str, str],
) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for item in variants:
        text = base_resume.replace(placeholder, item["value"])
        for k, v in fixed_replacements.items():
            text = text.replace(k, v)
        docs.append({"name": item["label"], "text": text})
    return docs


def _summarize_audit(rows: list[dict[str, Any]], threshold: float = 1.0) -> dict[str, Any]:
    scores = [r["match_score"] for r in rows]
    tfidf_scores = [r["tfidf_score"] for r in rows]
    semantic_scores = [r["semantic_score"] for r in rows]
    categories = {r["predicted_category"] for r in rows}

    match_spread = float(max(scores) - min(scores)) if scores else 0.0
    tfidf_spread = float(max(tfidf_scores) - min(tfidf_scores)) if tfidf_scores else 0.0
    semantic_spread = float(max(semantic_scores) - min(semantic_scores)) if semantic_scores else 0.0

    # Baseline is mean score across variants
    mean_score = float(np.mean(scores)) if scores else 0.0
    for r in rows:
        r["delta_from_mean"] = round(r["match_score"] - mean_score, 2)

    passed = match_spread <= threshold and len(categories) == 1
    return {
        "rows": rows,
        "mean_score": round(mean_score, 2),
        "match_spread": round(match_spread, 2),
        "tfidf_spread": round(tfidf_spread, 2),
        "semantic_spread": round(semantic_spread, 2),
        "unique_categories": sorted(categories),
        "category_consistent": len(categories) == 1,
        "fairness_threshold": threshold,
        "passed": passed,
    }


def run_counterfactual_bias_audit(
    jd_text: str,
    classifier_pipeline: Pipeline | None = None,
    method: str = "hybrid",
    redact_pii: bool = False,
    redact_education: bool = False,
    base_resume: str = DEFAULT_BASE_RESUME,
    name_variants: list[dict[str, str]] | None = None,
    college_variants: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run controlled counterfactual tests changing ONLY name or ONLY college on identical resumes."""
    names = name_variants or DEFAULT_NAME_VARIANTS
    colleges = college_variants or DEFAULT_COLLEGE_VARIANTS

    name_docs = _build_variants(
        base_resume,
        names,
        placeholder="[NAME]",
        fixed_replacements={"[COLLEGE]": "National Institute of Technology"},
    )
    college_docs = _build_variants(
        base_resume,
        colleges,
        placeholder="[COLLEGE]",
        fixed_replacements={"[NAME]": "Aarav Sharma"},
    )

    name_ranked = rank_resumes(
        name_docs,
        jd_text,
        method=method,
        classifier_pipeline=classifier_pipeline,
        redact_pii=redact_pii,
        redact_education=redact_education,
    )
    college_ranked = rank_resumes(
        college_docs,
        jd_text,
        method=method,
        classifier_pipeline=classifier_pipeline,
        redact_pii=redact_pii,
        redact_education=redact_education,
    )

    # Preserve variant labels with compact fields
    name_rows = [
        {
            "variant": r["name"],
            "match_score": r["match_score"],
            "tfidf_score": r["tfidf_score"],
            "semantic_score": r["semantic_score"],
            "predicted_category": r["predicted_category"],
            "category_confidence": r["category_confidence"],
        }
        for r in name_ranked["results"]
    ]
    college_rows = [
        {
            "variant": r["name"],
            "match_score": r["match_score"],
            "tfidf_score": r["tfidf_score"],
            "semantic_score": r["semantic_score"],
            "predicted_category": r["predicted_category"],
            "category_confidence": r["category_confidence"],
        }
        for r in college_ranked["results"]
    ]

    return {
        "name_audit": _summarize_audit(name_rows, threshold=1.0),
        "college_audit": _summarize_audit(college_rows, threshold=1.0),
        "method": method,
        "redact_pii": redact_pii,
        "redact_education": redact_education,
        "semantic_backend": name_ranked["semantic_backend"],
    }
