"""CLI script to train and evaluate Linear SVM & Random Forest resume classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.classifier import DEFAULT_MODELS_DIR, save_artifacts, train_and_evaluate
from src.dataset import load_resume_dataset, save_benchmark_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmartScreen classifiers.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional path to Kaggle Resume Dataset CSV (columns: Category, Resume).",
    )
    parser.add_argument(
        "--samples-per-category",
        type=int,
        default=35,
        help="Number of synthetic benchmark resumes per category when generating data/resumes.csv.",
    )
    parser.add_argument(
        "--redact-pii",
        action="store_true",
        help="Redact candidate names, emails, phones, and college names during training.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep exact duplicate resumes during train/test split (NOT recommended; can cause data leakage).",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(DEFAULT_MODELS_DIR),
        help="Output directory for trained model artifacts.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    kaggle_csv = Path("data/UpdatedResumeDataSet.csv")
    default_csv = Path("data/resumes.csv")
    if args.dataset:
        df = load_resume_dataset(args.dataset)
        source_label = args.dataset
    elif kaggle_csv.exists():
        df = load_resume_dataset(kaggle_csv)
        source_label = "Kaggle Resume Dataset (data/UpdatedResumeDataSet.csv)"
    elif default_csv.exists():
        df = load_resume_dataset(default_csv)
        source_label = str(default_csv)
    else:
        save_benchmark_csv(default_csv, samples_per_category=args.samples_per_category, seed=args.seed)
        df = load_resume_dataset(default_csv)
        source_label = f"{default_csv} (generated built-in benchmark)"

    deduplicate = not args.keep_duplicates
    print(f"Loaded {len(df)} rows across {df['Category'].nunique()} categories from: {source_label}")
    bundle = train_and_evaluate(
        df,
        test_size=0.25,
        seed=args.seed,
        redact_pii=args.redact_pii,
        deduplicate=deduplicate,
        dataset_name=source_label,
    )
    out_dir = save_artifacts(bundle, models_dir=args.models_dir)

    print(
        f"Unique resumes used: {bundle['unique_dataset_rows']} / {bundle['raw_dataset_rows']} "
        f"(deduplicated={bundle['deduplicated']})"
    )
    print(f"Train size: {bundle['train_size']} | Test size: {bundle['test_size']}")
    print(f"PII redacted during training: {bundle['pii_redacted_during_training']}\n")
    for name, m in bundle["metrics"].items():
        print(
            f"[{name}] Accuracy: {m['accuracy']:.4f} | "
            f"Macro F1: {m['macro_f1']:.4f} | "
            f"Weighted F1: {m['weighted_f1']:.4f}"
        )
    print(f"\nBest model: {bundle['best_model_name']}")
    print(f"Saved model artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
