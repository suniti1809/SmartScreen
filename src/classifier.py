"""Job category classification using TF-IDF + Linear SVM and Random Forest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import clean_text

DEFAULT_MODELS_DIR = Path("models")


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=12000,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9+#][a-zA-Z0-9+#./\-]*\b",
    )


def build_linear_svm_pipeline(seed: int = 42, cal_cv: int = 3) -> Pipeline:
    """TF-IDF + Calibrated Linear SVM for accurate, probability-aware multi-class classification."""
    base_svc = LinearSVC(C=1.0, random_state=seed, class_weight="balanced")
    if cal_cv >= 2:
        clf: Any = CalibratedClassifierCV(estimator=base_svc, cv=cal_cv, method="sigmoid")
    else:
        clf = base_svc
    return Pipeline(
        [
            ("tfidf", _build_vectorizer()),
            ("clf", clf),
        ]
    )


def build_random_forest_pipeline(seed: int = 42) -> Pipeline:
    """TF-IDF + Random Forest baseline classifier."""
    rf = RandomForestClassifier(
        n_estimators=250,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    return Pipeline(
        [
            ("tfidf", _build_vectorizer()),
            ("clf", rf),
        ]
    )


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = 42,
    redact_pii: bool = False,
    deduplicate: bool = True,
    dataset_name: str = "Resume Dataset",
) -> dict[str, Any]:
    """Train both Linear SVM and Random Forest classifiers on a stratified split."""
    raw_rows = int(len(df))
    working_df = df.copy()
    if deduplicate:
        working_df = working_df.drop_duplicates(subset=["Resume"]).reset_index(drop=True)
    unique_rows = int(len(working_df))

    cleaned_texts = working_df["Resume"].astype(str).apply(
        lambda t: clean_text(t, redact_personal_info=redact_pii, redact_education=redact_pii)
    )
    labels = working_df["Category"].astype(str)

    # Ensure every class has enough samples for stratified split (at least 3)
    class_counts = labels.value_counts()
    valid_classes = class_counts[class_counts >= 3].index
    mask = labels.isin(valid_classes)
    cleaned_texts = cleaned_texts[mask]
    labels = labels[mask]

    # Ensure test split has at least 1 sample per class
    min_test_frac = len(valid_classes) / max(1, len(labels))
    effective_test_size = max(test_size, min(0.45, min_test_frac + 0.02))

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned_texts,
        labels,
        test_size=effective_test_size,
        random_state=seed,
        stratify=labels,
    )

    min_train_count = int(y_train.value_counts().min())
    cal_cv = min(3, min_train_count)

    class_names = sorted(labels.unique().tolist())

    models = {
        "linear_svm": build_linear_svm_pipeline(seed=seed, cal_cv=cal_cv),
        "random_forest": build_random_forest_pipeline(seed=seed),
    }

    metrics: dict[str, Any] = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, preds, labels=class_names)

        metrics[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "labels": class_names,
        }

    # Select best model by macro F1 (Linear SVM usually leads on sparse TF-IDF text)
    best_model_name = max(metrics, key=lambda k: metrics[k]["macro_f1"])

    return {
        "models": models,
        "metrics": metrics,
        "labels": class_names,
        "best_model_name": best_model_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "raw_dataset_rows": raw_rows,
        "unique_dataset_rows": unique_rows,
        "deduplicated": deduplicate,
        "dataset_name": dataset_name,
        "num_categories": len(class_names),
        "pii_redacted_during_training": redact_pii,
    }


def save_artifacts(bundle: dict[str, Any], models_dir: str | Path = DEFAULT_MODELS_DIR) -> Path:
    """Persist trained pipelines and evaluation metadata to disk."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, pipe in bundle["models"].items():
        joblib.dump(pipe, out_dir / f"{name}.joblib")

    metadata = {
        "metrics": bundle["metrics"],
        "labels": bundle["labels"],
        "best_model_name": bundle["best_model_name"],
        "train_size": bundle["train_size"],
        "test_size": bundle["test_size"],
        "raw_dataset_rows": bundle.get("raw_dataset_rows", bundle["train_size"] + bundle["test_size"]),
        "unique_dataset_rows": bundle.get("unique_dataset_rows", bundle["train_size"] + bundle["test_size"]),
        "deduplicated": bundle.get("deduplicated", False),
        "dataset_name": bundle.get("dataset_name", "Resume Dataset"),
        "num_categories": bundle["num_categories"],
        "pii_redacted_during_training": bundle["pii_redacted_during_training"],
    }
    (out_dir / "evaluation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_dir


def load_artifacts(models_dir: str | Path = DEFAULT_MODELS_DIR) -> dict[str, Any]:
    """Load saved classifier pipelines and evaluation metadata."""
    in_dir = Path(models_dir)
    eval_path = in_dir / "evaluation.json"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Trained models not found in '{in_dir}'. Run `python train.py` first."
        )

    metadata = json.loads(eval_path.read_text(encoding="utf-8"))
    models: dict[str, Pipeline] = {}
    for name in ("linear_svm", "random_forest"):
        model_path = in_dir / f"{name}.joblib"
        if model_path.exists():
            models[name] = joblib.load(model_path)

    return {
        "models": models,
        **metadata,
    }


def predict_category(
    text: str,
    pipeline: Pipeline,
    redact_pii: bool = False,
    redact_education: bool = False,
    top_k: int = 3,
) -> dict[str, Any]:
    """Predict job category and top-k class probabilities for a resume."""
    cleaned = clean_text(
        text,
        redact_personal_info=redact_pii,
        redact_education=redact_education,
    )
    pred_label = str(pipeline.predict([cleaned])[0])

    top_predictions: list[dict[str, Any]] = []
    confidence = 1.0
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        classes = [str(c) for c in pipeline.classes_]
        order = np.argsort(probs)[::-1]
        confidence = float(probs[order[0]])
        for idx in order[:top_k]:
            top_predictions.append(
                {"category": classes[idx], "probability": round(float(probs[idx]), 4)}
            )
    else:
        top_predictions.append({"category": pred_label, "probability": 1.0})

    return {
        "category": pred_label,
        "confidence": round(confidence, 4),
        "top_predictions": top_predictions,
    }
