# HireMatch AI — Interpretable Resume–Job Matcher

**HireMatch AI** is a portfolio-grade NLP and Machine Learning system that evaluates how well a candidate's resume fits a job description, identifies concrete skill gaps with prerequisite-aware learning priorities, and explains its final **0–100 compatibility score** factor by factor.

> Built for clarity, reproducibility, and recruiter-friendly transparency: no databases, no auth boilerplate, no heavy runtime downloads—runs end-to-end offline on a standard Python ML stack.

---

## Problem Statement

Keyword-only Applicant Tracking Systems (ATS) miss semantic equivalence (e.g., `"JS"` vs `"JavaScript"`, `"k8s"` vs `"Kubernetes"`, `"sklearn"` vs `"Scikit-learn"`), ignore experience/degree context, and return opaque scores without telling candidates *what to learn next*.

**HireMatch AI** solves this with four modular capabilities:

1. **NLP Resume & Job Parsing** — cleans noisy text, segments sections, separates *required* vs *preferred* job requirements, extracts canonical skills/aliases, experience duration (merging overlapping date ranges), education level, and key entities (emails, URLs, degrees, institutions, certifications, role signals).
2. **ML-Based Matching & Ranking** — combines TF-IDF lexical similarity, Latent Semantic Analysis (SVD) cosine similarity, BM25, and structured overlap features inside interpretable supervised rankers benchmarked with **leakage-free `GroupKFold` CV on unseen jobs**.
3. **Prerequisite-Aware Skill Gap Analysis** — reports matched/missing required and preferred skills, then ranks missing skills into a learning roadmap using requirement tier, taxonomy importance, corpus IDF rarity, prerequisite readiness, and unlock value.
4. **Explained 0–100 Compatibility Score** — aggregates ML match probability, required skill coverage, experience alignment, education alignment, and preferred skill coverage into a human-readable breakdown and score band.

---

## Architecture

```mermaid
flowchart LR
    A[Resume Text / Upload] --> C[NLP Preprocessing<br/>preprocessing.py + taxonomy.py]
    B[Job Description / Upload] --> D[NLP Preprocessing<br/>Required vs Preferred Split]
    C --> E[Pair Feature Extractor<br/>TF-IDF + SVD LSA + BM25 + Structured]
    D --> E
    E --> F[Hybrid ML Matcher<br/>L2 Logistic Regression]
    C --> G[Skill Gap Analyzer<br/>Prerequisites + IDF + Tiering]
    D --> G
    F --> H[Compatibility Scorer<br/>Weighted 0-100 Breakdown]
    G --> H
    H --> I[CLI / JSON / Local Web UI]
```

### Repository Layout

```text
Resume_Job_Matcher/
├── app.py                          # Entry point: local Web UI (default) or CLI (--cli)
├── requirements.txt                # Core lightweight dependencies (+ optional extras)
├── pyproject.toml                  # Package metadata & pytest/console-script config
├── LICENSE                         # MIT License
├── data/
│   ├── README.md                   # Dataset provenance, schema, rubric & limitations
│   ├── resumes.jsonl               # 24 synthetic resumes across 6 CS/AI-ML tracks
│   ├── jobs.jsonl                  # 12 synthetic job descriptions (entry + senior)
│   ├── pairs.csv                   # 288 graded (resume_id, job_id, relevance_label) pairs
│   └── samples/                    # Standalone .txt files for instant demos
├── models/                         # Saved trained artifact (hirematch_model.joblib)
├── reports/
│   ├── metrics.json                # Reproducible CV metrics & feature weights
│   └── evaluation_overview.png     # Model comparison & coefficient chart
├── scripts/
│   ├── generate_dataset.py         # Deterministic synthetic data generator (seed=42)
│   ├── train_model.py              # Trains & saves default HybridLogisticMatcher
│   └── evaluate.py                 # GroupKFold CV benchmark & chart generation
├── src/hirematch/
│   ├── config.py                   # Pinned seed (42), paths, default scoring weights
│   ├── schemas.py                  # Typed dataclass contracts between modules
│   ├── taxonomy.py                 # Curated skill taxonomy, aliases & prerequisite graph
│   ├── preprocessing.py            # Cleaning, sectioning, skill/exp/edu/entity extraction
│   ├── features.py                 # TF-IDF, exact SVD (LSA), BM25 & structured features
│   ├── modeling.py                 # Baselines + Logistic, Ridge & GBDT matchers
│   ├── evaluation.py               # NDCG@K, P@K, R@K, MRR, Spearman, ROC-AUC, PR-AUC
│   ├── gap_analysis.py             # Matched/missing skills & learning priority ranking
│   ├── scoring.py                  # Interpretable 0–100 compatibility score & summary
│   ├── pipeline.py                 # End-to-end HireMatchPipeline orchestrator
│   ├── io_utils.py                 # Safe .txt/.md (+ optional .pdf/.docx) reader
│   ├── cli.py                      # Terminal interface (text & JSON output)
│   ├── web.py                      # Minimal stdlib http.server API & static host
│   └── static/index.html           # Clean single-page UI (paste, upload, sample, export)
└── tests/                          # 17 unit & integration tests (unittest / pytest)
```

---

## Quick Start (Reproducible Setup)

```bash
# 1. Clone and enter the repository
git clone <your-repo-url>
cd Resume_Job_Matcher

# 2. Create a virtual environment (Python 3.10+)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 3. Install core dependencies
pip install -r requirements.txt

# 4. (Optional) Regenerate synthetic data, train model, and reproduce evaluation
python scripts/generate_dataset.py
python scripts/train_model.py
python scripts/evaluate.py

# 5. Run unit & integration tests (works with stdlib unittest or pytest)
python -m unittest discover -s tests -v
```

### Run the Interfaces

**Local Web UI** (minimal single-page app — paste text, upload files, load sample match, download JSON):
```bash
python app.py
# Open http://127.0.0.1:8000
```

**Command-Line Interface**:
```bash
# Run on bundled ML student sample
python app.py --cli --sample

# Run on your own files
python app.py --cli --resume path/to/resume.txt --jd path/to/job.txt

# Emit JSON or paste interactively
python app.py --cli --sample --json --output report.json
python app.py --cli --stdin
```

> Optional PDF/DOCX uploads work automatically if you install `pypdf` and `python-docx`.

---

## Example Output

Running `python app.py --cli --sample` evaluates a synthetic CS (AI & ML) student resume (`data/samples/resume_ml_student.txt`) using aliases like `ML`, `NLP`, `sklearn`, and `JS` against `data/samples/jd_ml_intern.txt`:

```text
====================================================================
  HireMatch AI — Resume & Job Compatibility Report
====================================================================
  Candidate : Riya Sharma
  Target JD : Machine Learning Engineer Intern
  Score     : [##########################--] 93.4 / 100  (Strong Match)

  Summary   : Overall compatibility is 93.4/100 (Strong Match).
              Strongest factor: ML Match Score (100%).
              Key missing required skills: Docker.
              Biggest improvement lever: Preferred Skill Coverage (29%).

  Compatibility Breakdown
  ML Match Score               45% wt | 100.0/100 | +45.00 pts
  Required Skill Coverage      30% wt |  90.0/100 | +27.00 pts  (9/10)
  Experience Alignment         12% wt | 100.0/100 | +12.00 pts
  Education Alignment           8% wt | 100.0/100 | + 8.00 pts  (BS meets BS/MS)
  Preferred Skill Coverage      5% wt |  28.6/100 | + 1.43 pts  (2/7)

  Missing Required   : Docker
  Missing Preferred  : Amazon Web Services, Hugging Face, Large Language Models,
                       MLflow, Recommendation Systems

  Top Learning Priorities:
  1. [Medium | 64.3] Docker (required, Cloud & DevOps)
     Why    : Required by job description. Build Linux first for smoother ramp-up.
     Action : Write a multi-stage Dockerfile with slim base images and reproducible builds.
  2. [Medium | 54.2] Large Language Models (preferred, ML & AI)
     Why    : Preferred / nice-to-have skill. Prerequisites met — strong immediate next step.
     Action : Build a small evaluation harness for prompting, structured output, and failure analysis.
====================================================================
```

---

## Methodology & Evaluation Results

All models are evaluated using **4-fold `GroupKFold` cross-validation grouped by `job_id`** (`RANDOM_SEED = 42`). Every validation fold contains strictly **unseen job descriptions**—preventing vocabulary, IDF, and target leakage across train and test.

Dataset: **24 synthetic resumes × 12 jobs = 288 labeled pairs** across 6 engineering tracks (`0` Weak: 151, `1` Partial: 88, `2` Strong: 49). See [data/README.md](data/README.md) for provenance and the labeling rubric.

| Model | NDCG@5 | Precision@3 | Recall@5 | MRR | Spearman | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF Cosine (baseline) | 0.9606 | 0.8889 | 0.9164 | 0.9583 | 0.7147 | 0.9790 | 0.8891 |
| BM25 Baseline | 0.9450 | 0.8611 | 0.9164 | 0.9167 | 0.7189 | 0.9712 | 0.8808 |
| **Hybrid Logistic\*** | **0.9747** | **0.9167** | **0.9283** | **0.9583** | **0.8312** | **0.9945** | **0.9753** |
| Hybrid Ridge | 0.9850 | 0.9444 | 0.9449 | 0.9583 | 0.8480 | 0.9956 | 0.9803 |
| Hybrid GBDT (stumps) | 0.9442 | 0.8889 | 0.8914 | 0.9375 | 0.5531 | 0.9918 | 0.9618 |

*\*Default production model saved by `scripts/train_model.py`.*

![HireMatch AI Evaluation Summary](reports/evaluation_overview.png)

### Interpreting the Results
- **Hybrid features beat lexical baselines sharply**: `Hybrid Logistic` improves **PR-AUC by +0.086** (`0.8891 → 0.9753`) and **Spearman correlation by +0.117** (`0.7147 → 0.8312`) over TF-IDF cosine because combining SVD semantics with canonical required-skill coverage and experience alignment resolves synonym mismatches and seniority gaps.
- **Why Logistic Regression is the default (vs. Ridge or GBDT)**: `Hybrid Ridge` slightly edges out Logistic Regression on ordinal ranking metrics (`NDCG@5: 0.9850`) because it trains directly on graded labels (`0, 1, 2`) rather than binarizing `2` vs `{0, 1}`. `Hybrid Logistic` was chosen as the default compatibility component because it produces naturally **calibrated `[0, 1]` probabilities** and exact additive **log-odds feature attributions**. `Hybrid GBDT` had lower Spearman (`0.5531`) due to step-function ties and slight overfitting on 288 pairs.
- **Note on collinearity**: `preferred_skill_coverage` receives a negative standardized weight (`-0.5633`) alongside strongly positive `required_skill_coverage` (`+2.4648`), `skill_idf_overlap` (`+1.1523`), and `skill_jaccard` (`+0.5776`)—a classic multicollinearity effect when correlated skill-overlap features are fit on a small dataset.

---

## Key Technical Decisions & Trade-Offs

| Decision | Chosen Approach | Trade-Off |
|---|---|---|
| **Embeddings / Matching** | TF-IDF (1–2 grams) + exact SVD/LSA + BM25 + structured overlap | Deterministic, instant, offline, interpretable; slightly weaker paraphrase understanding than dense transformer encoders (e.g., `sentence-transformers`). |
| **Skill Normalization** | Version-controlled taxonomy (~85 core skills, 250+ aliases) with boundary-safe regex & masking | Zero hallucinations and transparent false-positive guards (`"Go"` ≠ `"go to"`, `"CV"` ≠ `"Computer Vision"`, `"JavaScript"` ≠ `"Java"`); requires manual updates for niche tools. |
| **Estimators** | Pure NumPy/SciPy exact `svds`, L-BFGS-B Logistic Regression (analytical gradient), closed-form Ridge | Crystal-clear math, reproducible, immune to heavy Cython binary/DLL conflicts; smaller estimator catalog than full `scikit-learn`. |
| **Web Interface** | Python stdlib `http.server` + single-file HTML/CSS/JS | Zero extra web framework dependencies; ideal for local demos, not intended as a multi-user production server. |
| **Evaluation** | `GroupKFold` by `job_id` | Prevents unseen-job leakage; synthetic rubric labels validate pipeline behavior rather than real recruiter agreement. |

---

## What I Learned

- **Evaluation leakage is easy to miss**: Splitting `(resume, job)` pairs randomly lets the exact same job description vocabulary and IDF appear in both train and test. Grouping folds by `job_id` gave a much more honest test of generalization.
- **Domain edge cases break naive regexes**: `"go to production"` triggered `"Go"`, `"BS/MS"` looked like a `Master's` requirement, and `"JavaScript"` shadowed `"Java"`. Writing targeted unit tests for each ambiguity made the NLP parser dramatically cleaner.
- **Feature memoization matters**: Re-running regex skill extraction inside pairwise feature transforms slowed CV down by >50×. Passing precomputed `ParsedDocument.skills` and deduplicating document vectors cut the full benchmark + test suite to ~20 seconds.
- **Explainability beats raw complexity**: On a compact dataset, linear models outperformed boosted stumps in ordinal ranking while remaining far easier to audit and debug.

---

## Limitations & Future Work

**Current Limitations**
- **Synthetic labels**: Relevance labels come from a noisy domain rubric on synthetic profiles (`data/README.md`), not blind human recruiter annotations. Real-world deployment requires human-labeled data and fairness/bias audits.
- **English-only curated taxonomy**: Niche domain frameworks or non-English resumes are not yet covered outside free-text TF-IDF/SVD tokens.
- **Rule-based section & date parsing**: Unusual multi-column PDF layouts or creative headings may reduce experience/degree extraction recall.

**Future Work**
1. Add an optional **`sentence-transformers`** dense-embedding backend and benchmark it head-to-head against SVD (LSA) using the same `GroupKFold` harness.
2. Evaluate on an openly licensed, human-annotated resume-job benchmark with **learning-to-rank** objectives (e.g., pairwise logistic loss / LambdaRank).
3. Support **bias & robustness audits** (e.g., counterfactual invariance checks when stripping candidate names, pronouns, and graduation years).
4. Add `resume -> top-N jobs` batch ranking mode in the Web UI and a lightweight FastAPI/Docker option if production deployment is needed.

---

## License

Released under the [MIT License](LICENSE).
