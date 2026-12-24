"""Deterministic generator for the HireMatch AI synthetic benchmark dataset.

Creates:
- data/resumes.jsonl  (24 synthetic resumes across 6 engineering tracks)
- data/jobs.jsonl     (12 synthetic job descriptions: junior + senior per track)
- data/pairs.csv      (288 graded relevance pairs: 0=Poor, 1=Partial, 2=Strong)
- data/samples/*.txt  (Standalone sample files for quick CLI / Web UI demos)

All randomness uses hirematch.config.RANDOM_SEED (42) for full reproducibility.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hirematch.config import DATA_DIR, RANDOM_SEED, SAMPLES_DIR
from hirematch.preprocessing import parse_job_description, parse_resume

# Related tracks used to produce realistic partial-fit cross-domain pairs.
TRACK_AFFINITY: dict[str, dict[str, float]] = {
    "ml_engineer": {"ml_engineer": 1.0, "data_scientist": 0.72, "data_engineer": 0.45, "backend_engineer": 0.30, "devops_cloud": 0.28, "frontend_engineer": 0.08},
    "data_scientist": {"data_scientist": 1.0, "ml_engineer": 0.72, "data_engineer": 0.50, "backend_engineer": 0.18, "devops_cloud": 0.12, "frontend_engineer": 0.10},
    "data_engineer": {"data_engineer": 1.0, "backend_engineer": 0.55, "data_scientist": 0.52, "ml_engineer": 0.42, "devops_cloud": 0.52, "frontend_engineer": 0.10},
    "backend_engineer": {"backend_engineer": 1.0, "data_engineer": 0.50, "devops_cloud": 0.50, "ml_engineer": 0.28, "frontend_engineer": 0.35, "data_scientist": 0.15},
    "frontend_engineer": {"frontend_engineer": 1.0, "backend_engineer": 0.35, "data_scientist": 0.08, "ml_engineer": 0.08, "data_engineer": 0.08, "devops_cloud": 0.08},
    "devops_cloud": {"devops_cloud": 1.0, "backend_engineer": 0.52, "data_engineer": 0.48, "ml_engineer": 0.30, "data_scientist": 0.12, "frontend_engineer": 0.12},
}

# Surface aliases intentionally used inside synthetic text to exercise normalization.
ALIAS_FORMS: dict[str, list[str]] = {
    "JavaScript": ["JS", "JavaScript", "ES6 JavaScript"],
    "TypeScript": ["TS", "TypeScript"],
    "Kubernetes": ["k8s", "Kubernetes"],
    "Scikit-learn": ["sklearn", "scikit-learn"],
    "Natural Language Processing": ["NLP", "Natural Language Processing"],
    "PostgreSQL": ["Postgres", "PostgreSQL"],
    "MongoDB": ["Mongo", "MongoDB"],
    "Amazon Web Services": ["AWS", "Amazon Web Services"],
    "Google Cloud Platform": ["GCP", "Google Cloud"],
    "TensorFlow": ["TF", "TensorFlow"],
    "React": ["React.js", "ReactJS", "React"],
    "Node.js": ["NodeJS", "Node.js"],
    "Machine Learning": ["ML", "Machine Learning"],
    "Deep Learning": ["DL", "Deep Learning"],
    "Large Language Models": ["LLMs", "Generative AI"],
    "REST APIs": ["RESTful APIs", "REST APIs"],
    "CI/CD": ["CI/CD", "GitHub Actions CI/CD"],
    "Unit Testing": ["pytest", "automated testing", "unit testing"],
    "Data Structures & Algorithms": ["DSA", "Data Structures and Algorithms"],
}

TRACK_PROFILES: dict[str, dict[str, object]] = {
    "ml_engineer": {
        "label": "Machine Learning Engineer",
        "core_skills": ["Python", "Machine Learning", "Scikit-learn", "PyTorch", "Pandas", "NumPy", "Git", "SQL"],
        "extra_skills": ["Deep Learning", "Natural Language Processing", "TensorFlow", "Feature Engineering", "Docker", "FastAPI", "MLOps", "MLflow", "Hugging Face", "Large Language Models", "RAG", "Amazon Web Services", "Unit Testing"],
        "summary_blurb": "Focused on designing, training, evaluating, and serving production ML models and NLP pipelines.",
        "project_lines": [
            "Built a text classification and ranking pipeline with cross-validation and error analysis.",
            "Deployed a real-time inference API behind Docker containers with latency monitoring.",
            "Improved model F1 score through domain feature engineering and hyperparameter tuning.",
        ],
    },
    "data_scientist": {
        "label": "Data Scientist",
        "core_skills": ["Python", "SQL", "Statistics", "Pandas", "NumPy", "Machine Learning", "Data Visualization", "Scikit-learn"],
        "extra_skills": ["A/B Testing", "Matplotlib", "Seaborn", "Tableau", "Power BI", "XGBoost", "Time Series Forecasting", "Feature Engineering", "Linear Algebra", "R", "SciPy", "BigQuery", "Communication"],
        "summary_blurb": "Experienced in statistical modeling, hypothesis testing, experimentation, and translating metrics into product decisions.",
        "project_lines": [
            "Designed and analyzed online A/B experiments to measure retention and conversion lift.",
            "Built executive dashboards highlighting churn drivers, seasonality, and cohort behavior.",
            "Trained boosted-tree forecasting models and communicated trade-offs to product stakeholders.",
        ],
    },
    "data_engineer": {
        "label": "Data Engineer",
        "core_skills": ["Python", "SQL", "ETL", "PostgreSQL", "Apache Spark", "Git", "Linux"],
        "extra_skills": ["Apache Airflow", "dbt", "Snowflake", "BigQuery", "Apache Kafka", "Docker", "Amazon Web Services", "Google Cloud Platform", "CI/CD", "Unit Testing", "Bash", "Pandas"],
        "summary_blurb": "Specialized in reliable batch and streaming data pipelines, warehouse modeling, and automated data quality checks.",
        "project_lines": [
            "Authored idempotent Airflow DAGs ingesting millions of events daily into cloud warehouses.",
            "Refactored legacy SQL ETL scripts into tested dbt models with lineage documentation.",
            "Optimized PySpark joins and partitioning to cut nightly pipeline runtime by 40%.",
        ],
    },
    "backend_engineer": {
        "label": "Backend Software Engineer",
        "core_skills": ["Python", "REST APIs", "SQL", "PostgreSQL", "Git", "Docker", "Unit Testing"],
        "extra_skills": ["FastAPI", "Django", "Flask", "Java", "Spring Boot", "Node.js", "Redis", "MongoDB", "Microservices", "System Design", "CI/CD", "Linux", "Amazon Web Services", "Data Structures & Algorithms", "Go"],
        "summary_blurb": "Focused on scalable backend services, clean REST API design, relational modeling, and reliable production systems.",
        "project_lines": [
            "Built low-latency RESTful APIs with structured validation, pagination, and comprehensive tests.",
            "Designed PostgreSQL schemas and composite indexes improving p95 query latency by 55%.",
            "Containerized backend microservices and automated CI/CD checks on every pull request.",
        ],
    },
    "frontend_engineer": {
        "label": "Frontend Engineer",
        "core_skills": ["JavaScript", "TypeScript", "React", "HTML", "CSS", "Git", "REST APIs"],
        "extra_skills": ["Next.js", "Vue.js", "Tailwind CSS", "Node.js", "Unit Testing", "CI/CD", "GraphQL", "Agile", "Communication", "Problem Solving"],
        "summary_blurb": "Passionate about accessible, responsive single-page applications, component architecture, and crisp UI performance.",
        "project_lines": [
            "Migrated a legacy dashboard to strict TypeScript and reusable React component primitives.",
            "Improved Core Web Vitals and keyboard accessibility across responsive mobile layouts.",
            "Integrated frontend state management with paginated REST API endpoints and mock tests.",
        ],
    },
    "devops_cloud": {
        "label": "Cloud & DevOps Engineer",
        "core_skills": ["Linux", "Docker", "Kubernetes", "CI/CD", "Amazon Web Services", "Git", "Bash"],
        "extra_skills": ["Terraform", "Google Cloud Platform", "Microsoft Azure", "Python", "PostgreSQL", "Microservices", "System Design", "Go", "REST APIs", "Unit Testing"],
        "summary_blurb": "Experienced automating cloud infrastructure, container orchestration, deployment pipelines, and service observability.",
        "project_lines": [
            "Provisioned isolated staging and production environments with reusable Terraform modules.",
            "Migrated monolithic workloads to Kubernetes deployments with readiness probes and autoscaling.",
            "Built zero-downtime GitHub Actions CI/CD pipelines with automated security and smoke tests.",
        ],
    },
}

FAKE_NAMES = [
    "Aarav Patel", "Maya Lin", "Daniel Brooks", "Priya Nair",
    "Lucas Meyer", "Sofia Morales", "Noah Kim", "Ananya Rao",
    "Ethan Wright", "Hannah Chen", "Omar Farooq", "Chloe Dubois",
    "Rohan Kulkarni", "Grace Park", "Liam O'Connor", "Neha Verma",
    "Mateo Silva", "Zoe Campbell", "Kavya Iyer", "Benjamin Ross",
    "Elena Novak", "Tariq Hassan", "Isabella Rossi", "Devon Carter",
]

UNIVERSITIES = [
    "State University of Technology",
    "Pacific Institute of Science",
    "Northbridge Engineering College",
    "Lakeview Polytechnic University",
    "Metro University",
    "Summit Institute of Technology",
]

COMPANIES = [
    "Northstar Analytics", "Helios Labs", "Veridian Cloud", "Beacon Systems",
    "Cinder Data", "Aperture AI", "Harbor Software", "Meridian Tech",
    "Orbit Logistics", "Pinecone Health", "Strata Retail", "VectorWorks",
]

SENIORITY_TIERS = [
    ("Student / Intern", 0.5, "Bachelor's", 2),
    ("Junior", 1.5, "Bachelor's", 2),
    ("Mid-Level", 3.5, "Master's", 3),
    ("Senior", 5.5, "Master's", 3),
]

JOB_BLUEPRINTS = [
    ("J01", "ml_engineer", "Machine Learning Engineer Intern", 0, 2,
     ["Python", "Machine Learning", "Scikit-learn", "Pandas", "NumPy", "Git"],
     ["PyTorch", "Natural Language Processing", "Docker", "SQL"]),
    ("J02", "ml_engineer", "Senior Machine Learning Engineer", 3, 3,
     ["Python", "Machine Learning", "PyTorch", "Deep Learning", "Natural Language Processing", "Docker", "MLOps", "Git"],
     ["Large Language Models", "RAG", "Hugging Face", "FastAPI", "Amazon Web Services"]),
    ("J03", "data_scientist", "Junior Data Scientist", 1, 2,
     ["Python", "SQL", "Statistics", "Pandas", "Data Visualization", "Scikit-learn"],
     ["A/B Testing", "Tableau", "Seaborn", "Communication"]),
    ("J04", "data_scientist", "Lead Data Scientist", 4, 3,
     ["Python", "SQL", "Statistics", "Machine Learning", "A/B Testing", "XGBoost", "Feature Engineering", "Communication"],
     ["Time Series Forecasting", "BigQuery", "R", "Power BI"]),
    ("J05", "data_engineer", "Associate Data Engineer", 1, 2,
     ["Python", "SQL", "ETL", "PostgreSQL", "Git", "Linux"],
     ["Apache Airflow", "dbt", "Docker", "Pandas"]),
    ("J06", "data_engineer", "Senior Data Engineer", 4, 2,
     ["Python", "SQL", "ETL", "Apache Spark", "Apache Airflow", "dbt", "Snowflake", "Amazon Web Services"],
     ["Apache Kafka", "Docker", "CI/CD", "Terraform"]),
    ("J07", "backend_engineer", "Junior Backend Developer", 1, 2,
     ["Python", "REST APIs", "SQL", "PostgreSQL", "Git", "Unit Testing"],
     ["FastAPI", "Docker", "Linux", "Data Structures & Algorithms"]),
    ("J08", "backend_engineer", "Senior Backend Engineer", 4, 2,
     ["Python", "REST APIs", "PostgreSQL", "Docker", "Microservices", "System Design", "CI/CD", "Redis"],
     ["FastAPI", "Go", "Amazon Web Services", "Kubernetes"]),
    ("J09", "frontend_engineer", "Junior Frontend Developer", 0.5, 2,
     ["JavaScript", "React", "HTML", "CSS", "Git", "REST APIs"],
     ["TypeScript", "Tailwind CSS", "Unit Testing"]),
    ("J10", "frontend_engineer", "Senior Frontend Engineer", 4, 2,
     ["JavaScript", "TypeScript", "React", "Next.js", "HTML", "CSS", "Unit Testing", "CI/CD"],
     ["GraphQL", "Node.js", "Tailwind CSS", "Agile"]),
    ("J11", "devops_cloud", "Junior Cloud Engineer", 1, 2,
     ["Linux", "Docker", "Git", "Bash", "CI/CD", "Amazon Web Services"],
     ["Kubernetes", "Python", "Terraform"]),
    ("J12", "devops_cloud", "Senior DevOps & Platform Engineer", 4, 2,
     ["Linux", "Docker", "Kubernetes", "Terraform", "CI/CD", "Amazon Web Services", "Bash", "Python"],
     ["Google Cloud Platform", "Microservices", "System Design", "Go"]),
]


def _surface_form(skill: str, rng: random.Random) -> str:
    forms = ALIAS_FORMS.get(skill)
    if forms:
        return rng.choice(forms)
    return skill


def _build_resume(
    idx: int,
    track: str,
    tier_idx: int,
    rng: random.Random,
) -> dict[str, object]:
    profile = TRACK_PROFILES[track]
    name = FAKE_NAMES[idx]
    tier_label, exp_years, degree_label, degree_level = SENIORITY_TIERS[tier_idx]
    core_skills = list(profile["core_skills"])  # type: ignore[arg-type]
    extra_skills = list(profile["extra_skills"])  # type: ignore[arg-type]

    # Juniors have most core skills + a few extras; seniors have all core + many extras.
    core_keep = max(4, len(core_skills) - (2 - min(tier_idx, 2)))
    chosen_core = rng.sample(core_skills, k=min(core_keep, len(core_skills)))
    extra_count = rng.randint(2 + tier_idx, min(len(extra_skills), 4 + tier_idx * 2))
    chosen_extras = rng.sample(extra_skills, k=extra_count)

    # Occasionally mix in 1-2 adjacent-track skills for realistic generalist resumes.
    adjacent_pool = ["Git", "Communication", "Collaboration", "Problem Solving", "Agile", "Docker", "SQL"]
    cross_skills = rng.sample([s for s in adjacent_pool if s not in chosen_core and s not in chosen_extras], k=rng.randint(0, 2))
    all_skills = list(dict.fromkeys(chosen_core + chosen_extras + cross_skills))
    surface_skills = [_surface_form(s, rng) for s in all_skills]

    company = rng.choice(COMPANIES)
    uni = rng.choice(UNIVERSITIES)
    end_year = 2026
    start_year = max(2017, int(round(end_year - max(0.5, exp_years))))
    grad_year = max(2016, start_year)
    email_slug = name.lower().replace(" ", ".").replace("'", "")
    projects = rng.sample(list(profile["project_lines"]), k=2)  # type: ignore[arg-type]

    degree_text = (
        f"Master of Science in Computer Science ({grad_year})"
        if degree_level >= 3
        else f"B.S. in Computer Science ({grad_year})"
    )
    field_text = "Artificial Intelligence & Machine Learning" if track in {"ml_engineer", "data_scientist"} and tier_idx in {0, 2} else "Computer Science"
    degree_text = f"{degree_label} in {field_text}, {uni} ({grad_year})"

    text = "\n".join([
        name,
        f"{tier_label} {profile['label']}",
        f"Email: {email_slug}@example.com | GitHub: https://github.com/{email_slug.replace('.', '')}",
        "",
        "Summary",
        f"{tier_label} {profile['label']} with {exp_years:g} years of experience. {profile['summary_blurb']}",
        "",
        "Skills",
        ", ".join(surface_skills),
        "",
        "Experience",
        f"{tier_label} {profile['label']} | {company} | Jan {start_year} - Present",
        f"- {projects[0]}",
        f"- {projects[1]}",
        f"- Worked daily with {', '.join(surface_skills[:min(5, len(surface_skills))])}.",
        "",
        "Education",
        degree_text,
    ])

    return {
        "resume_id": f"R{idx + 1:02d}",
        "name": name,
        "track": track,
        "seniority": tier_label,
        "experience_years_truth": exp_years,
        "degree_level_truth": degree_level,
        "text": text,
    }


def _build_job(blueprint: tuple, rng: random.Random) -> dict[str, object]:
    job_id, track, title, min_years, min_degree, req_skills, pref_skills = blueprint
    profile = TRACK_PROFILES[track]
    company = rng.choice(COMPANIES)
    degree_str = "Master's degree" if min_degree >= 3 else "Bachelor's degree"
    req_surface = [_surface_form(s, rng) for s in req_skills]
    pref_surface = [_surface_form(s, rng) for s in pref_skills]

    text = "\n".join([
        title,
        f"Company: {company}",
        "",
        "About the Role",
        f"We are seeking a {title} to join our {profile['label']} team. {profile['summary_blurb']}",
        "",
        "Required Qualifications",
        f"- {min_years:g}+ years of experience in a relevant engineering or analytics role.",
        f"- {degree_str} in Computer Science, Data Science, or a related quantitative field.",
        f"- Hands-on experience with {', '.join(req_surface[:4])}.",
        f"- Strong foundation in {', '.join(req_surface[4:])}." if len(req_surface) > 4 else "- Strong software fundamentals.",
        "",
        "Preferred Qualifications",
        f"- Nice to have: familiarity with {', '.join(pref_surface)}.",
        "",
        "Responsibilities",
        f"- {profile['project_lines'][0]}",  # type: ignore[index]
        f"- Collaborate with cross-functional partners to ship maintainable solutions.",
    ])

    return {
        "job_id": job_id,
        "track": track,
        "title": title,
        "min_years_truth": float(min_years),
        "min_degree_truth": int(min_degree),
        "required_skills_truth": req_skills,
        "preferred_skills_truth": pref_skills,
        "text": text,
    }


def _compute_rubric_label(
    resume_record: dict[str, object],
    job_record: dict[str, object],
    rng: random.Random,
) -> tuple[int, float]:
    """Generate a realistic graded relevance label (0, 1, 2) with mild human noise."""
    parsed_res = parse_resume(str(resume_record["text"]))
    res_skills = set(parsed_res.skills)
    req_skills = set(job_record["required_skills_truth"])  # type: ignore[arg-type]
    pref_skills = set(job_record["preferred_skills_truth"])  # type: ignore[arg-type]

    req_cov = len(res_skills & req_skills) / max(1, len(req_skills))
    pref_cov = len(res_skills & pref_skills) / max(1, len(pref_skills))
    res_exp = float(resume_record["experience_years_truth"])  # type: ignore[arg-type]
    min_exp = float(job_record["min_years_truth"])  # type: ignore[arg-type]
    exp_fit = 1.0 if min_exp <= 0 or res_exp >= min_exp else max(0.0, res_exp / min_exp)
    edu_fit = 1.0 if int(resume_record["degree_level_truth"]) >= int(job_record["min_degree_truth"]) else 0.7  # type: ignore[arg-type]
    track_fit = TRACK_AFFINITY[str(resume_record["track"])][str(job_record["track"])]

    # Small Gaussian noise simulates subjective recruiter variance.
    noise = rng.gauss(0.0, 0.055)
    latent = 0.42 * req_cov + 0.25 * track_fit + 0.16 * exp_fit + 0.09 * pref_cov + 0.08 * edu_fit + noise
    if latent >= 0.72:
        label = 2  # Strong match
    elif latent >= 0.47:
        label = 1  # Partial match
    else:
        label = 0  # Weak match
    return label, round(max(0.0, min(1.0, latent)), 4)


def _write_samples() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    sample_resume = """Riya Sharma
Computer Science (AI & ML) Senior Student
Email: riya.sharma@example.com | GitHub: https://github.com/riyasharma-ml | LinkedIn: https://linkedin.com/in/riyasharma-ml

Summary
Final-year Computer Science (AI & ML) student with 1 year of hands-on internship and research experience building NLP, recommendation, and ML systems in Python.

Skills
Python, SQL, ML, NLP, sklearn, PyTorch, Pandas, NumPy, Matplotlib, Seaborn, FastAPI, Git, JS, React, PostgreSQL

Experience
Machine Learning Intern | Aperture AI | May 2025 - Present
- Built a resume parsing and TF-IDF ranking prototype improving top-3 shortlist precision from 0.61 to 0.78.
- Deployed a lightweight FastAPI inference endpoint with automated pytest unit tests.

Undergraduate Research Assistant | Northbridge Engineering College | Jan 2025 - May 2025
- Evaluated text classification baselines (Logistic Regression, SVM, SVD) on imbalanced corpora using F1 and PR-AUC.

Education
B.Tech in Computer Science (AI & ML), Northbridge Engineering College (2026)

Certifications
DeepLearning.AI Natural Language Processing Specialization Certificate
"""
    sample_jd = """Machine Learning Engineer Intern
Company: Helios Labs

About the Role
Join our Applied AI team to build, evaluate, and ship NLP and ranking features for our developer productivity platform.

Required Qualifications
- 0+ years of experience (final-year BS/MS students or recent graduates welcome).
- Bachelor's degree in Computer Science, Data Science, AI & ML, or related quantitative field.
- Strong proficiency in Python, Machine Learning, scikit-learn, and Natural Language Processing.
- Experience with Pandas, NumPy, SQL, and Git version control.
- Familiarity with Docker and writing unit tests.

Preferred Qualifications
- Nice to have: PyTorch, Hugging Face Transformers, FastAPI, MLflow, or AWS.
- Exposure to Recommendation Systems or Large Language Models is a bonus.

Responsibilities
- Clean, preprocess, and analyze noisy text datasets.
- Benchmark baseline models against supervised rankers using NDCG@K and precision/recall.
- Collaborate with backend engineers to expose reproducible model APIs.
"""
    (SAMPLES_DIR / "resume_ml_student.txt").write_text(sample_resume, encoding="utf-8")
    (SAMPLES_DIR / "jd_ml_intern.txt").write_text(sample_jd, encoding="utf-8")


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    resumes: list[dict[str, object]] = []
    idx = 0
    for track in TRACK_PROFILES:
        for tier_idx in range(4):
            resumes.append(_build_resume(idx, track, tier_idx, rng))
            idx += 1

    jobs = [_build_job(bp, rng) for bp in JOB_BLUEPRINTS]

    with (DATA_DIR / "resumes.jsonl").open("w", encoding="utf-8") as fh:
        for record in resumes:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    with (DATA_DIR / "jobs.jsonl").open("w", encoding="utf-8") as fh:
        for record in jobs:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    pairs_path = DATA_DIR / "pairs.csv"
    with pairs_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["resume_id", "job_id", "relevance_label", "latent_score", "same_track"])
        counts = {0: 0, 1: 0, 2: 0}
        for res in resumes:
            for job in jobs:
                label, latent = _compute_rubric_label(res, job, rng)
                counts[label] += 1
                same_track = int(res["track"] == job["track"])
                writer.writerow([res["resume_id"], job["job_id"], label, latent, same_track])

    _write_samples()
    # Quick sanity check that job parser runs cleanly.
    _ = parse_job_description(str(jobs[0]["text"]))
    print(
        f"Generated {len(resumes)} resumes, {len(jobs)} jobs, {sum(counts.values())} pairs "
        f"(labels: 0={counts[0]}, 1={counts[1]}, 2={counts[2]}) using seed={RANDOM_SEED}."
    )


if __name__ == "__main__":
    main()
