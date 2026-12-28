"""SmartScreen — Streamlit web application."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.bias_audit import (
    DEFAULT_BASE_RESUME,
    run_counterfactual_bias_audit,
)
from src.classifier import DEFAULT_MODELS_DIR, load_artifacts, train_and_evaluate
from src.dataset import load_resume_dataset, save_benchmark_csv
from src.pdf_parser import extract_text_from_file, extract_text_from_upload
from src.preprocessing import get_skill_extractor_backend
from src.ranker import get_dense_backend_name, rank_resumes

st.set_page_config(
    page_title="SmartScreen — Resume Screener",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean CSS for skill pills and metric cards
st.markdown(
    """
    <style>
    .skill-pill {
        display: inline-block;
        padding: 3px 10px;
        margin: 2px 4px 2px 0;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 500;
    }
    .pill-match {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
    }
    .pill-miss {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    .pill-extra {
        background-color: #e0f2fe;
        color: #075985;
        border: 1px solid #7dd3fc;
    }
    .pill-jd {
        background-color: #f1f5f9;
        color: #334155;
        border: 1px solid #cbd5e1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_pills(skills: list[str], css_class: str, empty_label: str = "None") -> str:
    if not skills:
        return f"<span style='color:#64748b;font-size:0.85rem;'>{empty_label}</span>"
    return "".join(f"<span class='skill-pill {css_class}'>{s}</span>" for s in skills)


@st.cache_resource(show_spinner=False)
def _load_or_train_models():
    models_dir = Path(DEFAULT_MODELS_DIR)
    if (models_dir / "evaluation.json").exists():
        try:
            return load_artifacts(models_dir)
        except Exception:
            # Saved model incompatible with current Python/scikit-learn version; retrain fresh
            pass

    kaggle_csv = Path("data/UpdatedResumeDataSet.csv")
    csv_path = kaggle_csv if kaggle_csv.exists() else Path("data/resumes.csv")
    if not csv_path.exists():
        save_benchmark_csv(csv_path)
    df = load_resume_dataset(csv_path)
    bundle = train_and_evaluate(
        df,
        deduplicate=True,
        dataset_name="Kaggle Resume Dataset (data/UpdatedResumeDataSet.csv)"
        if kaggle_csv.exists()
        else str(csv_path),
    )
    from src.classifier import save_artifacts

    save_artifacts(bundle, models_dir)
    return load_artifacts(models_dir)


def _load_sample_jds() -> dict[str, str]:
    jd_path = Path("data/sample_jds.json")
    if jd_path.exists():
        return json.loads(jd_path.read_text(encoding="utf-8"))
    return {
        "NLP / ML Engineer (Default)": (
            "Looking for an NLP / Machine Learning Engineer skilled in Python, SQL, "
            "Scikit-learn, NLP, Transformers, BERT, PyTorch, spaCy, FastAPI, Docker, and AWS."
        )
    }


def _load_sample_resumes() -> list[dict[str, str]]:
    sample_dir = Path("data/sample_resumes")
    if not sample_dir.exists():
        return []
    docs: list[dict[str, str]] = []
    for path in sorted(sample_dir.glob("*.pdf")):
        docs.append({"name": path.name, "text": extract_text_from_file(path)})
    return docs


def _plot_confusion_matrix(cm_list: list[list[int]], labels: list[str], title: str):
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Category",
        xlabel="Predicted Category",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=7.5,
            )
    fig.tight_layout()
    return fig


def _plot_bias_bars(rows: list[dict], title: str):
    df = pd.DataFrame(rows).sort_values("match_score", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, max(3.2, len(df) * 0.42)))
    colors = ["#2563eb" if "[Redacted" not in v else "#16a34a" for v in df["variant"]]
    ax.barh(df["variant"], df["match_score"], color=colors, height=0.6)
    ax.set_xlabel("Match Score (%)")
    ax.set_title(title)
    x_min = max(0, df["match_score"].min() - 5)
    x_max = min(100, df["match_score"].max() + 5)
    if x_max - x_min < 10:
        x_min = max(0, x_min - 5)
        x_max = min(100, x_max + 5)
    ax.set_xlim(x_min, x_max)
    for idx, val in enumerate(df["match_score"]):
        ax.text(val + 0.3, idx, f"{val:.1f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    return fig


# ---------- Main App ----------
artifacts = _load_or_train_models()
sample_jds = _load_sample_jds()

with st.sidebar:
    st.title("SmartScreen")
    st.caption("HR first-pass NLP classifier, ranker & skill-gap analyzer")

    st.divider()
    classifier_choice = st.selectbox(
        "Category Classifier",
        options=list(artifacts["models"].keys()),
        index=0 if artifacts["best_model_name"] in artifacts["models"] else 0,
        format_func=lambda k: "Linear SVM (TF-IDF)" if k == "linear_svm" else "Random Forest (TF-IDF)",
    )
    ranking_method = st.selectbox(
        "Ranking Method",
        options=["hybrid", "tfidf", "semantic"],
        format_func=lambda k: {
            "hybrid": "Hybrid (TF-IDF + Semantic + Skills)",
            "tfidf": "TF-IDF Cosine Similarity",
            "semantic": "Semantic Embeddings Cosine",
        }[k],
    )

    st.divider()
    st.subheader("Bias Mitigation (Blind Screening)")
    redact_pii = st.checkbox("Redact name, email, phone & URLs", value=True)
    redact_education = st.checkbox("Redact college / university names", value=False)

    st.divider()
    st.markdown("**Active NLP Backends**")
    st.caption(f"Skills: `{get_skill_extractor_backend()}`")
    st.caption(f"Semantic: `{get_dense_backend_name()}`")
    st.caption(f"Categories: `{artifacts['num_categories']}` roles trained")

active_pipeline = artifacts["models"][classifier_choice]

st.title("SmartScreen")
st.write(
    "Upload PDF resumes (or load the included samples), paste a Job Description, and get a "
    "ranked shortlist with predicted job categories, match scores, and skill-gap analysis."
)

tab_screen, tab_models, tab_bias = st.tabs(
    ["Rank & Skill Gap", "Classifier Performance", "Bias & Fairness Audit"]
)

# ================= TAB 1: SCREENING =================
with tab_screen:
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.subheader("1. Job Description")
        selected_sample_jd = st.selectbox("Quick-load sample JD", list(sample_jds.keys()))
        jd_text = st.text_area(
            "Paste Job Description",
            value=sample_jds[selected_sample_jd],
            height=220,
            key=f"jd_{selected_sample_jd}",
        )

    with col_right:
        st.subheader("2. Candidate Resumes")
        use_samples = st.checkbox(
            "Use included sample PDF resumes (data/sample_resumes/)",
            value=True,
        )
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, or TXT resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )

    run_btn = st.button("Analyze & Rank Resumes", type="primary", use_container_width=True)

    if run_btn or use_samples or uploaded_files:
        resumes_input: list[dict[str, str]] = []
        parse_errors: list[str] = []

        if uploaded_files:
            for uf in uploaded_files:
                try:
                    text = extract_text_from_upload(uf.name, uf.getvalue())
                    if text.strip():
                        resumes_input.append({"name": uf.name, "text": text})
                    else:
                        parse_errors.append(f"{uf.name}: no extractable text found.")
                except Exception as exc:
                    parse_errors.append(f"{uf.name}: {exc}")

        if use_samples and not uploaded_files:
            resumes_input = _load_sample_resumes()
        elif use_samples and uploaded_files:
            # Allow combining uploaded + samples cleanly when user keeps checkbox on
            existing_names = {r["name"] for r in resumes_input}
            for s_doc in _load_sample_resumes():
                if s_doc["name"] not in existing_names:
                    resumes_input.append(s_doc)

        for err in parse_errors:
            st.warning(err)

        if not jd_text.strip():
            st.info("Paste a Job Description to rank candidates.")
        elif not resumes_input:
            st.info("Upload at least one PDF/DOCX/TXT resume or enable sample resumes.")
        else:
            output = rank_resumes(
                resumes=resumes_input,
                jd_text=jd_text,
                method=ranking_method,
                classifier_pipeline=active_pipeline,
                redact_pii=redact_pii,
                redact_education=redact_education,
            )
            results = output["results"]
            jd_skills = output["jd_skills"]

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Resumes Screened", len(results))
            m2.metric("Top Match Score", f"{results[0]['match_score']:.1f}%")
            m3.metric("JD Skills Detected", len(jd_skills))
            m4.metric("Top Candidate Category", results[0]["predicted_category"])

            st.markdown("**Extracted Job Description Skills**")
            st.markdown(_render_pills(jd_skills, "pill-jd", "No taxonomy skills detected in JD."), unsafe_allow_html=True)

            st.subheader("Ranked Candidate Shortlist")
            table_rows = [
                {
                    "Rank": r["rank"],
                    "Candidate / File": r["name"],
                    "Predicted Category": r["predicted_category"],
                    "Conf. (%)": r["category_confidence"],
                    "Match Score (%)": r["match_score"],
                    "TF-IDF (%)": r["tfidf_score"],
                    "Semantic (%)": r["semantic_score"],
                    "Skill Coverage (%)": r["skill_coverage"],
                    "Matched": r["matched_count"],
                    "Missing": r["missing_count"],
                }
                for r in results
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            st.subheader("Skill-Gap Breakdown")
            for r in results:
                header = (
                    f"#{r['rank']}  {r['name']}  —  Match: {r['match_score']:.1f}%  |  "
                    f"Category: {r['predicted_category']} ({r['category_confidence']:.0f}%)  |  "
                    f"Skills: {r['matched_count']}/{r['jd_skill_count']} matched"
                )
                with st.expander(header, expanded=(r["rank"] == 1)):
                    pcol1, pcol2, pcol3 = st.columns(3)
                    pcol1.progress(min(1.0, r["match_score"] / 100.0), text=f"Overall Match: {r['match_score']:.1f}%")
                    pcol2.progress(min(1.0, r["tfidf_score"] / 100.0), text=f"TF-IDF Cosine: {r['tfidf_score']:.1f}%")
                    pcol3.progress(min(1.0, r["skill_coverage"] / 100.0), text=f"Skill Coverage: {r['skill_coverage']:.1f}%")

                    scol1, scol2, scol3 = st.columns(3)
                    with scol1:
                        st.markdown(f"**Matched Skills ({r['matched_count']})**")
                        st.markdown(_render_pills(r["matched_skills"], "pill-match", "No direct matches"), unsafe_allow_html=True)
                    with scol2:
                        st.markdown(f"**Missing Skills ({r['missing_count']})**")
                        st.markdown(_render_pills(r["missing_skills"], "pill-miss", "No missing skills"), unsafe_allow_html=True)
                    with scol3:
                        st.markdown(f"**Additional Candidate Skills ({len(r['extra_skills'])})**")
                        st.markdown(_render_pills(r["extra_skills"], "pill-extra", "None"), unsafe_allow_html=True)

                    if r["top_predictions"]:
                        st.caption(
                            "Top predicted categories: "
                            + " · ".join(
                                f"{p['category']} ({p['probability']*100:.1f}%)" for p in r["top_predictions"]
                            )
                        )
                    with st.expander("Preview extracted text"):
                        st.text(r["raw_text"][:2500])

            # CSV export
            csv_data = pd.DataFrame(table_rows).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Ranking Results (CSV)",
                data=csv_data,
                file_name="resume_ranking_results.csv",
                mime="text/csv",
            )


# ================= TAB 2: MODEL PERFORMANCE =================
with tab_models:
    st.subheader("Job Category Classifier Comparison")
    st.caption(
        f"Dataset: **{artifacts.get('dataset_name', 'Resume Dataset')}**  ·  "
        f"Unique resumes: {artifacts.get('unique_dataset_rows', artifacts['train_size'] + artifacts['test_size'])} "
        f"(of {artifacts.get('raw_dataset_rows', artifacts['train_size'] + artifacts['test_size'])} raw rows)  ·  "
        f"Leak-free stratified split: {artifacts['train_size']} train / {artifacts['test_size']} test "
        f"across {artifacts['num_categories']} categories."
    )

    comp_rows = []
    for name, m in artifacts["metrics"].items():
        comp_rows.append(
            {
                "Model": "Linear SVM (Calibrated)" if name == "linear_svm" else "Random Forest",
                "Accuracy": f"{m['accuracy']*100:.2f}%",
                "Macro F1": f"{m['macro_f1']*100:.2f}%",
                "Weighted F1": f"{m['weighted_f1']*100:.2f}%",
                "Selected Best": "Yes" if name == artifacts["best_model_name"] else "",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if "linear_svm" in artifacts["metrics"]:
            m = artifacts["metrics"]["linear_svm"]
            st.pyplot(_plot_confusion_matrix(m["confusion_matrix"], m["labels"], "Linear SVM Confusion Matrix"))
    with c2:
        if "random_forest" in artifacts["metrics"]:
            m = artifacts["metrics"]["random_forest"]
            st.pyplot(_plot_confusion_matrix(m["confusion_matrix"], m["labels"], "Random Forest Confusion Matrix"))

    st.info(
        "Want to train on the full Kaggle Resume Dataset (`UpdatedResumeDataSet.csv` or `Resume.csv`)? "
        "Run: `python train.py --dataset path/to/UpdatedResumeDataSet.csv` and restart the app."
    )


# ================= TAB 3: BIAS AUDIT (STRETCH GOAL) =================
with tab_bias:
    st.subheader("Counterfactual Bias & Fairness Audit")
    st.write(
        "This test holds candidate skills, experience, and projects **100% identical** while changing "
        "only the **candidate name** or **college/university**. An unbiased first-pass screener should "
        "produce nearly identical scores (spread ≤ 1.0%) and the exact same predicted job category."
    )

    audit_jd = st.text_area(
        "Job Description used for counterfactual audit",
        value=sample_jds.get("NLP / ML Engineer (Default)", list(sample_jds.values())[0]),
        height=130,
        key="bias_audit_jd",
    )
    audit_col1, audit_col2 = st.columns(2)
    audit_redact_pii = audit_col1.checkbox("Enable PII redaction (names/contact)", value=redact_pii, key="audit_pii")
    audit_redact_edu = audit_col2.checkbox("Enable college/university redaction", value=redact_education, key="audit_edu")

    with st.expander("Inspect base counterfactual resume template"):
        st.text(DEFAULT_BASE_RESUME)

    audit_results = run_counterfactual_bias_audit(
        jd_text=audit_jd,
        classifier_pipeline=active_pipeline,
        method=ranking_method,
        redact_pii=audit_redact_pii,
        redact_education=audit_redact_edu,
    )

    na = audit_results["name_audit"]
    ca = audit_results["college_audit"]

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Name Score Spread", f"{na['match_spread']:.2f}%", "PASS" if na["passed"] else "CHECK")
    b2.metric("Name Category Stable", "Yes" if na["category_consistent"] else "No")
    b3.metric("College Score Spread", f"{ca['match_spread']:.2f}%", "PASS" if ca["passed"] else "CHECK")
    b4.metric("College Category Stable", "Yes" if ca["category_consistent"] else "No")

    chart_l, chart_r = st.columns(2)
    with chart_l:
        st.markdown("**Name Perturbation Test**")
        st.pyplot(_plot_bias_bars(na["rows"], "Match Score Across Candidate Names"))
        st.dataframe(pd.DataFrame(na["rows"]), use_container_width=True, hide_index=True)

    with chart_r:
        st.markdown("**College / University Perturbation Test**")
        st.pyplot(_plot_bias_bars(ca["rows"], "Match Score Across Colleges / Universities"))
        st.dataframe(pd.DataFrame(ca["rows"]), use_container_width=True, hide_index=True)

    st.markdown(
        """
        ### Bias Discussion & Mitigation Notes
        - **Why bias can appear even in classical NLP:** Bag-of-words / TF-IDF models and dense embeddings can
          pick up **spurious correlations** between university names, geographic locations, or culturally linked
          names and certain job categories present in the training corpus.
        - **Cosine similarity drift:** Even without learned weights, adding extra tokens (e.g., longer university
          names like *City Institute of Technology*) changes document length normalization and can slightly shift
          TF-IDF or dense vector cosine similarity.
        - **Practical mitigations built into this tool:**
          1. Toggle **PII & education redaction** before classification and scoring.
          2. Use **structured skill-gap coverage** alongside text similarity so hiring decisions stay anchored
             on job-relevant competencies.
          3. Run **regular counterfactual audits** whenever retraining on a new resume dataset.
        """
    )
