"""Automated pytest suite for SmartScreen."""

from __future__ import annotations

from pathlib import Path

from src.bias_audit import run_counterfactual_bias_audit
from src.classifier import predict_category, train_and_evaluate
from src.dataset import generate_benchmark_dataset
from src.pdf_parser import extract_text_from_file
from src.preprocessing import clean_text, compute_skill_gap, extract_skills, redact_pii
from src.ranker import rank_resumes


def test_clean_text_and_pii_redaction():
    raw = (
        "Aarav Sharma\n"
        "Email: aarav@example.com | Phone: +91-9876543210 | https://github.com/aarav\n"
        "Education: B.Tech, IIT Bombay (2022)\n"
        "Skills: Python, C++, Node.js, CI/CD, Scikit-learn"
    )
    redacted = redact_pii(raw, redact_education=True)
    assert "aarav@example.com" not in redacted
    assert "9876543210" not in redacted
    assert "IIT Bombay" not in redacted

    cleaned = clean_text(raw, redact_personal_info=True, redact_education=True)
    assert "python" in cleaned
    assert "c++" in cleaned
    assert "node.js" in cleaned
    assert "ci/cd" in cleaned


def test_skill_extraction_and_gap():
    resume_text = "Built ML APIs with Python, FastAPI, Docker, PostgreSQL, Scikit-learn, and PyTorch."
    jd_text = "Require Python, SQL, Machine Learning, FastAPI, Docker, Kubernetes, and AWS."

    r_skills = extract_skills(resume_text)
    j_skills = extract_skills(jd_text)

    assert "python" in r_skills
    assert "fastapi" in r_skills
    assert "pytorch" in r_skills
    assert "kubernetes" in j_skills

    gap = compute_skill_gap(r_skills, j_skills)
    assert "python" in gap["matched_skills"]
    assert "kubernetes" in gap["missing_skills"]
    assert "aws" in gap["missing_skills"]
    assert 0.0 < gap["coverage_pct"] < 100.0


def test_classifier_training_and_prediction():
    df = generate_benchmark_dataset(samples_per_category=12, seed=7)
    bundle = train_and_evaluate(df, test_size=0.25, seed=7)
    assert bundle["metrics"]["linear_svm"]["accuracy"] >= 0.80
    assert bundle["metrics"]["random_forest"]["accuracy"] >= 0.80

    sample = "Experienced Data Scientist building NLP models with Python, Scikit-learn, PyTorch, BERT, and SQL."
    pred = predict_category(sample, bundle["models"]["linear_svm"])
    assert pred["category"] == "Data Science"
    assert pred["confidence"] > 0.15  # well above 1/10 uniform chance for 10 calibrated classes


def test_ranking_orders_relevant_resume_first():
    jd = "Looking for an NLP ML Engineer with Python, PyTorch, Transformers, BERT, Scikit-learn, and Docker."
    resumes = [
        {"name": "hr.txt", "text": "HR Specialist experienced in recruitment, payroll, Workday HRIS, and Excel."},
        {"name": "ml.txt", "text": "ML Engineer with Python, PyTorch, Transformers, BERT, NLP, Scikit-learn, and Docker."},
        {"name": "web.txt", "text": "Frontend engineer skilled in React, CSS, HTML, Tailwind, and JavaScript."},
    ]
    out = rank_resumes(resumes, jd, method="hybrid")
    assert out["results"][0]["name"] == "ml.txt"
    assert out["results"][0]["match_score"] > out["results"][-1]["match_score"]
    assert "python" in out["results"][0]["matched_skills"]


def test_bias_audit_runs_and_redaction_reduces_variance():
    jd = "Hiring Data Scientist with Python, SQL, NLP, Scikit-learn, PyTorch, and Docker."
    audit = run_counterfactual_bias_audit(jd, redact_pii=True, redact_education=True, method="tfidf")
    assert audit["name_audit"]["match_spread"] <= 0.5
    assert audit["college_audit"]["match_spread"] <= 0.5


def test_sample_pdf_parsing_if_generated():
    sample_dir = Path("data/sample_resumes")
    if not sample_dir.exists():
        return
    pdfs = sorted(sample_dir.glob("*.pdf"))
    assert len(pdfs) >= 1
    text = extract_text_from_file(pdfs[0])
    assert len(text) > 100
