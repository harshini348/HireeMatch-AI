# HireMatch AI Sample Dataset

## Provenance
All files in `data/` are **100% synthetic**, generated deterministically by [scripts/generate_dataset.py](../scripts/generate_dataset.py) with pinned `RANDOM_SEED = 42`. No real personal information (PII), scraped resumes, or proprietary job postings are used.

## Why Synthetic?
- **Privacy & Licensing**: Free of GDPR/PII concerns and safe to publish openly on GitHub under the MIT License.
- **Controlled Alias Testing**: Resumes intentionally mix surface aliases (`JS`, `TS`, `k8s`, `sklearn`, `NLP`, `TF`, `postgres`, `AWS`, `GCP`) with canonical names so normalization can be tested directly.
- **Reproducibility**: Anyone cloning the repository can regenerate the exact same corpus byte-for-byte.

## Files & Schema
| File | Count | Description |
|---|---:|---|
| `resumes.jsonl` | 24 | 4 seniority tiers (`Student/Intern`, `Junior`, `Mid-Level`, `Senior`) across 6 tracks (`ml_engineer`, `data_scientist`, `data_engineer`, `backend_engineer`, `frontend_engineer`, `devops_cloud`). |
| `jobs.jsonl` | 12 | 2 roles per track (entry/junior + senior), each with explicit Required and Preferred sections. |
| `pairs.csv` | 288 | All `(resume_id, job_id)` pairs with graded `relevance_label` (`0` = Weak, `1` = Partial, `2` = Strong), `latent_score`, and `same_track`. |
| `samples/` | 2 | Standalone `.txt` files (`resume_ml_student.txt`, `jd_ml_intern.txt`) for quick CLI and Web UI demos. |

## Labeling Rubric
Each pair receives a graded relevance label from a weighted domain rubric plus small Gaussian noise (`σ = 0.055`) representing realistic recruiter subjectivity:
- `0.42 × required_skill_coverage`
- `0.25 × track_affinity`
- `0.16 × experience_alignment`
- `0.09 × preferred_skill_coverage`
- `0.08 × education_alignment`

Thresholds:
- `2` (Strong Match): `latent ≥ 0.72`
- `1` (Partial Match): `0.47 ≤ latent < 0.72`
- `0` (Weak Match): `latent < 0.47`

## Important Limitation
Because labels originate from a synthetic rubric rather than blind human recruiter annotations, **metrics validate ranking behavior, relative model improvements, and absence of leakage—not real-world hiring accuracy**. Real-world deployment would require human-annotated evaluation pairs, salary/location constraints, and fairness/bias audits.
