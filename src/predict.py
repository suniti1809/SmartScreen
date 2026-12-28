"""Standard prediction & ranking entry point for SmartScreen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.classifier import DEFAULT_MODELS_DIR, load_artifacts, predict_category
from src.pdf_parser import extract_text_from_file
from src.ranker import rank_resumes


def predict_resume(
    text: str,
    model_name: str | None = None,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    redact_pii: bool = True,
    redact_education: bool = False,
) -> dict:
    """Predict the job category and confidence for a single resume text."""
    artifacts = load_artifacts(models_dir)
    selected = model_name or artifacts["best_model_name"]
    pipeline = artifacts["models"][selected]
    return predict_category(text, pipeline, redact_pii=redact_pii, redact_education=redact_education)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict category and rank resumes against a JD.")
    parser.add_argument("--resume", type=str, required=False, help="Path to a PDF, DOCX, or TXT resume.")
    parser.add_argument("--jd", type=str, required=False, help="Job description text (optional).")
    parser.add_argument("--method", choices=["hybrid", "tfidf", "semantic"], default="hybrid")
    args = parser.parse_args()

    artifacts = load_artifacts(DEFAULT_MODELS_DIR)
    clf = artifacts["models"][artifacts["best_model_name"]]

    if args.resume:
        resume_path = Path(args.resume)
        text = extract_text_from_file(resume_path)
        docs = [{"name": resume_path.name, "text": text}]
    else:
        sample_dir = Path("data/sample_resumes")
        docs = [{"name": p.name, "text": extract_text_from_file(p)} for p in sorted(sample_dir.glob("*.pdf"))]

    jd_text = args.jd
    if not jd_text:
        jd_file = Path("data/sample_jds.json")
        if jd_file.exists():
            jds = json.loads(jd_file.read_text(encoding="utf-8"))
            jd_text = next(iter(jds.values()))
        else:
            jd_text = "Python, SQL, Machine Learning, NLP, Scikit-learn, PyTorch, Docker, AWS"

    output = rank_resumes(docs, jd_text, method=args.method, classifier_pipeline=clf, redact_pii=True)
    for r in output["results"]:
        print(
            f"#{r['rank']} {r['name']} | Category: {r['predicted_category']} ({r['category_confidence']:.1f}%) | "
            f"Match: {r['match_score']:.1f}% | Skills: {r['matched_count']}/{r['jd_skill_count']}"
        )


if __name__ == "__main__":
    main()
