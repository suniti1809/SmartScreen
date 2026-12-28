"""Resume ranking engine: TF-IDF cosine similarity, Sentence-BERT (with LSA fallback), and hybrid."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize

from src.preprocessing import clean_text, compute_skill_gap, extract_skills


@lru_cache(maxsize=1)
def _load_sbert_model(model_name: str = "all-MiniLM-L6-v2"):
    """Attempt to load Sentence-BERT model; return None if package/model unavailable."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception:
        return None


def get_dense_backend_name(model_name: str = "all-MiniLM-L6-v2") -> str:
    """Describe which semantic embedding backend is currently active."""
    if _load_sbert_model(model_name) is not None:
        return f"Sentence-BERT ({model_name})"
    return "Dense Semantic Fallback (TF-IDF + SVD/LSA)"


def _build_tfidf_similarity_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9+#][a-zA-Z0-9+#./\-]*\b",
    )


def score_tfidf_cosine(resume_texts: list[str], jd_text: str) -> np.ndarray:
    """Compute cosine similarity between each resume and a job description using TF-IDF."""
    if not resume_texts or not jd_text.strip():
        return np.zeros(len(resume_texts), dtype=float)

    corpus = [jd_text] + resume_texts
    vec = _build_tfidf_similarity_vectorizer()
    matrix = vec.fit_transform(corpus)
    sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    return np.clip(sims, 0.0, 1.0)


def score_semantic_cosine(
    resume_texts: list[str],
    jd_text: str,
    model_name: str = "all-MiniLM-L6-v2",
) -> tuple[np.ndarray, str]:
    """Compute cosine similarity using Sentence-BERT embeddings (or LSA/SVD fallback)."""
    if not resume_texts or not jd_text.strip():
        return np.zeros(len(resume_texts), dtype=float), get_dense_backend_name(model_name)

    sbert = _load_sbert_model(model_name)
    if sbert is not None:
        corpus = [jd_text] + resume_texts
        embeddings = sbert.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
        sims = np.dot(embeddings[1:], embeddings[0])
        return np.clip(sims, 0.0, 1.0), f"Sentence-BERT ({model_name})"

    # Graceful offline fallback: character + word n-gram TF-IDF projected with TruncatedSVD (LSA)
    corpus = [jd_text] + resume_texts
    tfidf = _build_tfidf_similarity_vectorizer()
    X = tfidf.fit_transform(corpus)
    n_docs, n_features = X.shape
    n_components = min(64, max(2, min(n_docs, n_features) - 1))

    if n_features <= 3 or n_docs < 2:
        sims = cosine_similarity(X[0:1], X[1:]).flatten()
    else:
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        dense = normalize(svd.fit_transform(X))
        sims = np.dot(dense[1:], dense[0])

    return np.clip(sims, 0.0, 1.0), "Dense Semantic Fallback (TF-IDF + SVD/LSA)"


def rank_resumes(
    resumes: list[dict[str, str]],
    jd_text: str,
    method: str = "hybrid",
    classifier_pipeline: Pipeline | None = None,
    redact_pii: bool = False,
    redact_education: bool = False,
    tfidf_weight: float = 0.45,
    semantic_weight: float = 0.40,
    skill_weight: float = 0.15,
) -> dict[str, Any]:
    """Rank resumes against a job description with match scores, categories, and skill gaps.

    Parameters
    ----------
    resumes: list of dicts with keys ``name`` and ``text``.
    jd_text: raw job description text.
    method: one of ``"tfidf"``, ``"semantic"``, or ``"hybrid"``.
    """
    if not resumes:
        return {
            "results": [],
            "jd_skills": [],
            "method": method,
            "semantic_backend": get_dense_backend_name(),
        }

    cleaned_jd = clean_text(jd_text, redact_personal_info=False)
    jd_skills = extract_skills(jd_text)

    cleaned_resumes = [
        clean_text(r["text"], redact_personal_info=redact_pii, redact_education=redact_education)
        for r in resumes
    ]

    tfidf_scores = score_tfidf_cosine(cleaned_resumes, cleaned_jd)
    semantic_scores, semantic_backend = score_semantic_cosine(cleaned_resumes, cleaned_jd)

    results: list[dict[str, Any]] = []
    for idx, r in enumerate(resumes):
        raw_text = r["text"]
        cleaned_text = cleaned_resumes[idx]
        resume_skills = extract_skills(raw_text)
        gap = compute_skill_gap(resume_skills, jd_skills)
        skill_ratio = gap["coverage_pct"] / 100.0

        t_score = float(tfidf_scores[idx])
        s_score = float(semantic_scores[idx])

        if method == "tfidf":
            final_score = t_score
        elif method == "semantic":
            final_score = s_score
        else:
            weight_sum = tfidf_weight + semantic_weight + skill_weight
            if weight_sum <= 0:
                weight_sum = 1.0
            final_score = (
                tfidf_weight * t_score
                + semantic_weight * s_score
                + skill_weight * skill_ratio
            ) / weight_sum

        pred_category = "N/A"
        pred_confidence = 0.0
        top_predictions: list[dict[str, Any]] = []
        if classifier_pipeline is not None:
            pred_category = str(classifier_pipeline.predict([cleaned_text])[0])
            if hasattr(classifier_pipeline, "predict_proba"):
                probs = classifier_pipeline.predict_proba([cleaned_text])[0]
                classes = [str(c) for c in classifier_pipeline.classes_]
                order = np.argsort(probs)[::-1]
                pred_confidence = float(probs[order[0]])
                for c_idx in order[:3]:
                    top_predictions.append(
                        {"category": classes[c_idx], "probability": round(float(probs[c_idx]), 4)}
                    )

        results.append(
            {
                "name": r["name"],
                "predicted_category": pred_category,
                "category_confidence": round(pred_confidence * 100.0, 1),
                "top_predictions": top_predictions,
                "match_score": round(final_score * 100.0, 1),
                "tfidf_score": round(t_score * 100.0, 1),
                "semantic_score": round(s_score * 100.0, 1),
                "skill_coverage": gap["coverage_pct"],
                "matched_skills": gap["matched_skills"],
                "missing_skills": gap["missing_skills"],
                "extra_skills": gap["extra_skills"],
                "matched_count": gap["matched_count"],
                "missing_count": gap["missing_count"],
                "jd_skill_count": gap["jd_skill_count"],
                "resume_skills": resume_skills,
                "raw_text": raw_text,
                "cleaned_text": cleaned_text,
            }
        )

    results.sort(key=lambda item: (item["match_score"], item["skill_coverage"]), reverse=True)
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    return {
        "results": results,
        "jd_skills": jd_skills,
        "method": method,
        "semantic_backend": semantic_backend,
    }
