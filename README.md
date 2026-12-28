# SmartScreen

An end-to-end **NLP classification, semantic ranking, skill-gap analysis, and bias-auditing** application for HR first-pass resume screening.

**Live Demo:** [https://smartscreen.streamlit.app/](https://smartscreen.streamlit.app/)

## Features Implemented

1. **Resume Cleaning & Skill Extraction** (`src/preprocessing.py`, `src/skills.py`)
   - Cleans URLs, emails, phone numbers, punctuation, and whitespace while preserving technical tokens (`C++`, `C#`, `Node.js`, `CI/CD`, `A/B testing`).
   - Optional PII & education redaction for blind screening.
   - Extracts canonical skills across 100+ curated technical & business skills using **spaCy `PhraseMatcher`** (when installed) plus bounded regex taxonomy matching.
2. **Job Category Classification** (`src/classifier.py`, `train.py`)
   - **TF-IDF (unigrams + bigrams, sublinear TF) + Calibrated Linear SVM**
   - **TF-IDF + Random Forest**
   - Stratified train/test evaluation with Accuracy, Macro F1, Weighted F1, and confusion matrices.
3. **Resume Ranking vs. Job Description** (`src/ranker.py`)
   - **TF-IDF Cosine Similarity**
   - **Sentence-BERT (`all-MiniLM-L6-v2`) Embeddings Cosine Similarity** (automatically falls back to **TruncatedSVD / LSA dense semantic embeddings** if `sentence-transformers` is not installed).
   - **Hybrid Ranking** blending TF-IDF similarity, semantic similarity, and skill coverage.
   - **Skill-Gap Analysis**: matched skills, missing JD skills, additional candidate skills, and coverage %.
4. **Interactive Streamlit Web App** (`app.py`)
   - Upload multiple **PDF / DOCX / TXT** resumes or use the included sample PDF resumes.
   - Paste any Job Description or quick-pick a sample JD.
   - Ranked shortlist table, CSV export, expandable skill-gap breakdowns, classifier performance charts, and a live **Bias & Fairness Audit** tab.
5. **Stretch Goal: Bias & Fairness Testing** (`src/bias_audit.py`)
   - Controlled counterfactual tests swapping **only candidate name** (across gender & cultural backgrounds) or **only college/university** on identical resumes.
   - Measures score spread, TF-IDF spread, semantic spread, and category stability — with and without PII/education redaction.

## Project Structure

```text
├── data/                        # Kaggle Resume Dataset CSV & sample PDFs
├── notebooks/
│   └── eda_and_experiments.ipynb # EDA & classifier experiments
├── src/
│   ├── preprocess.py            # Cleaning, PII redaction, skill extraction
│   ├── train.py                 # CLI classifier training & evaluation
│   ├── predict.py               # CLI prediction & JD ranking
│   ├── skills.py                # Curated skills taxonomy & aliases
│   ├── preprocessing.py         # Core preprocessing implementation
│   ├── pdf_parser.py            # PDF (PyMuPDF/pypdf), DOCX, TXT parsing
│   ├── classifier.py            # TF-IDF + Linear SVM & Random Forest
│   ├── ranker.py                # TF-IDF cosine, SBERT/LSA, hybrid, skill-gap
│   ├── bias_audit.py            # Counterfactual name & college bias tests
│   └── dataset.py               # Kaggle CSV loader & benchmark helper
├── models/                      # Saved trained models & evaluation.json
├── tests/
│   └── test_pipeline.py         # Pytest verification suite
├── app.py                       # Streamlit web app
├── requirements.txt
├── README.md
