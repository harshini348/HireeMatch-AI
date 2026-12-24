"""Curated canonical skill taxonomy, aliases, prerequisites, and study guidance.

Keeping the taxonomy explicit and version-controlled gives students and recruiters
transparent normalization (e.g., "JS" -> "JavaScript", "k8s" -> "Kubernetes") with
zero runtime model downloads.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SkillSpec:
    """Metadata for a single canonical skill."""

    canonical: str
    category: str
    aliases: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    core_weight: float = 1.0  # Relative foundational importance (0.6 - 1.3)
    case_sensitive_aliases: tuple[str, ...] = ()
    action_tip: str = ""


# Curated across common CS / AI-ML / Data / Software Engineering roles.
SKILL_SPECS: tuple[SkillSpec, ...] = (
    # --- Programming Languages ---
    SkillSpec(
        "Python",
        "Languages",
        ("python3", "python 3", "py"),
        core_weight=1.25,
        action_tip="Build small data processing or CLI projects using type hints and pytest.",
    ),
    SkillSpec(
        "JavaScript",
        "Languages",
        ("js", "ecmascript", "es6", "es2015", "vanilla js", "java script"),
        core_weight=1.15,
        action_tip="Practice async/await, DOM manipulation, and ES6 modules in a mini web app.",
    ),
    SkillSpec(
        "TypeScript",
        "Languages",
        ("ts", "type script"),
        prerequisites=("JavaScript",),
        core_weight=1.05,
        action_tip="Migrate a JavaScript project to strict TypeScript interfaces and generics.",
    ),
    SkillSpec(
        "Java",
        "Languages",
        ("core java", "java 17", "java 21", "j2ee"),
        core_weight=1.1,
        action_tip="Review OOP design patterns, collections, and build a REST service with Spring Boot.",
    ),
    SkillSpec(
        "C++",
        "Languages",
        ("cpp", "c/c++"),
        core_weight=1.05,
        action_tip="Practice STL containers, memory management, and algorithmic problem solving.",
    ),
    SkillSpec(
        "C#",
        "Languages",
        ("csharp", "c-sharp", ".net c#"),
        core_weight=1.0,
        action_tip="Build a small Web API with ASP.NET Core and LINQ.",
    ),
    SkillSpec(
        "Go",
        "Languages",
        ("golang",),
        case_sensitive_aliases=("Go",),
        core_weight=1.0,
        action_tip="Implement a concurrent HTTP microservice using goroutines and channels.",
    ),
    SkillSpec(
        "Rust",
        "Languages",
        ("rustlang",),
        core_weight=0.95,
        action_tip="Work through Rust ownership, borrowing, and build a fast CLI utility.",
    ),
    SkillSpec(
        "R",
        "Languages",
        ("r language", "r programming", "rstudio", "r-lang"),
        case_sensitive_aliases=("R",),
        core_weight=0.95,
        action_tip="Practice tidyverse data wrangling and statistical modeling notebooks in RStudio.",
    ),
    SkillSpec(
        "SQL",
        "Languages",
        ("structured query language", "t-sql", "pl/sql", "ansi sql"),
        core_weight=1.25,
        action_tip="Master JOINs, CTEs, window functions, and query indexing on a sample database.",
    ),
    SkillSpec(
        "HTML",
        "Languages",
        ("html5",),
        core_weight=0.85,
        action_tip="Learn semantic HTML5 tags and accessible form markup.",
    ),
    SkillSpec(
        "CSS",
        "Languages",
        ("css3", "scss", "sass"),
        prerequisites=("HTML",),
        core_weight=0.85,
        action_tip="Build responsive layouts with Flexbox, CSS Grid, and mobile-first breakpoints.",
    ),
    SkillSpec(
        "Bash",
        "Languages",
        ("shell scripting", "shell script", "sh", "zsh"),
        core_weight=0.9,
        action_tip="Automate repeatable build, file, and log-processing tasks with shell scripts.",
    ),
    # --- ML & AI ---
    SkillSpec(
        "Machine Learning",
        "ML & AI",
        ("ml", "machine-learning", "supervised learning", "unsupervised learning", "predictive modeling"),
        prerequisites=("Python", "Statistics"),
        core_weight=1.3,
        action_tip="Implement end-to-end classification and regression pipelines with cross-validation.",
    ),
    SkillSpec(
        "Deep Learning",
        "ML & AI",
        ("dl", "neural networks", "deep neural networks", "dnn", "cnn", "rnn", "lstm"),
        prerequisites=("Machine Learning", "Linear Algebra"),
        core_weight=1.15,
        action_tip="Train and regularize a neural network from scratch, then replicate it in PyTorch.",
    ),
    SkillSpec(
        "Natural Language Processing",
        "ML & AI",
        ("nlp", "text mining", "text classification", "information extraction", "computational linguistics"),
        prerequisites=("Python", "Machine Learning"),
        core_weight=1.15,
        action_tip="Build a text classification and entity-extraction pipeline comparing TF-IDF and transformers.",
    ),
    SkillSpec(
        "Large Language Models",
        "ML & AI",
        ("llm", "llms", "generative ai", "genai", "gen ai", "foundation models", "gpt", "prompt engineering"),
        prerequisites=("Natural Language Processing",),
        core_weight=1.1,
        action_tip="Build a small evaluation harness for prompting, structured output, and failure analysis.",
    ),
    SkillSpec(
        "RAG",
        "ML & AI",
        ("retrieval-augmented generation", "retrieval augmented generation"),
        prerequisites=("Large Language Models", "Natural Language Processing"),
        core_weight=1.0,
        action_tip="Create a local document Q&A pipeline and evaluate retrieval recall alongside faithfulness.",
    ),
    SkillSpec(
        "Computer Vision",
        "ML & AI",
        ("image processing", "object detection", "image classification", "image segmentation"),
        prerequisites=("Python", "Deep Learning"),
        core_weight=1.05,
        action_tip="Fine-tune a pretrained CNN on a small image dataset and inspect confusion matrices.",
    ),
    SkillSpec(
        "OpenCV",
        "ML & AI",
        ("cv2", "open cv"),
        prerequisites=("Python",),
        core_weight=0.9,
        action_tip="Practice image transforms, edge detection, and contour tracking with OpenCV.",
    ),
    SkillSpec(
        "Scikit-learn",
        "ML & AI",
        ("scikit learn", "sklearn", "sci-kit learn"),
        prerequisites=("Python", "Machine Learning"),
        core_weight=1.15,
        action_tip="Build reusable Pipelines with ColumnTransformer, GridSearchCV, and proper metrics.",
    ),
    SkillSpec(
        "PyTorch",
        "ML & AI",
        ("torch", "pytorch lightning"),
        prerequisites=("Python", "Deep Learning"),
        core_weight=1.15,
        action_tip="Write a custom Dataset, DataLoader, training loop, and checkpointing script.",
    ),
    SkillSpec(
        "TensorFlow",
        "ML & AI",
        ("tensor flow", "tf2", "tf 2"),
        case_sensitive_aliases=("TF",),
        prerequisites=("Python", "Deep Learning"),
        core_weight=1.05,
        action_tip="Train a model with tf.data and Keras callbacks, then export a SavedModel.",
    ),
    SkillSpec(
        "Keras",
        "ML & AI",
        ("tf.keras",),
        prerequisites=("Python", "Deep Learning"),
        core_weight=0.9,
        action_tip="Build and compare Sequential vs Functional API architectures with regularization.",
    ),
    SkillSpec(
        "Hugging Face",
        "ML & AI",
        ("huggingface", "transformers library", "hf transformers", "hugging face transformers"),
        prerequisites=("Natural Language Processing", "PyTorch"),
        core_weight=1.05,
        action_tip="Fine-tune a compact transformer (e.g., DistilBERT) and track validation F1.",
    ),
    SkillSpec(
        "XGBoost",
        "ML & AI",
        ("xg boost", "gradient boosting", "lightgbm", "catboost", "gbdt"),
        prerequisites=("Machine Learning", "Scikit-learn"),
        core_weight=1.0,
        action_tip="Tune boosted trees on tabular data and explain predictions with feature importance/SHAP.",
    ),
    SkillSpec(
        "MLOps",
        "ML & AI",
        ("ml ops", "model deployment", "model monitoring", "ml lifecycle"),
        prerequisites=("Machine Learning", "Docker", "Git"),
        core_weight=1.05,
        action_tip="Containerize a trained model, version datasets/artifacts, and add latency/drift checks.",
    ),
    SkillSpec(
        "MLflow",
        "ML & AI",
        ("ml flow",),
        prerequisites=("Machine Learning", "Python"),
        core_weight=0.9,
        action_tip="Log parameters, CV metrics, and model artifacts across multiple training runs.",
    ),
    SkillSpec(
        "Feature Engineering",
        "ML & AI",
        ("feature extraction", "feature selection", "dimensionality reduction"),
        prerequisites=("Machine Learning", "Pandas"),
        core_weight=1.05,
        action_tip="Run ablation studies comparing baseline features against engineered domain features.",
    ),
    SkillSpec(
        "Recommendation Systems",
        "ML & AI",
        ("recommender systems", "recsys", "collaborative filtering", "content-based filtering"),
        prerequisites=("Machine Learning", "Linear Algebra"),
        core_weight=0.95,
        action_tip="Evaluate ranking metrics (NDCG@K, Precision@K, MRR) on a user-item interaction matrix.",
    ),
    SkillSpec(
        "Time Series Forecasting",
        "ML & AI",
        ("time series", "time-series", "forecasting", "arima", "prophet"),
        prerequisites=("Statistics", "Python"),
        core_weight=0.95,
        action_tip="Use walk-forward validation instead of random splits on temporal datasets.",
    ),
    SkillSpec(
        "Reinforcement Learning",
        "ML & AI",
        ("rl", "q-learning", "ppo", "dqn"),
        prerequisites=("Python", "Deep Learning"),
        core_weight=0.85,
        action_tip="Implement tabular Q-learning and DQN on a Gymnasium control environment.",
    ),
    # --- Data & Analytics ---
    SkillSpec(
        "Pandas",
        "Data & Analytics",
        ("pd",),
        prerequisites=("Python",),
        core_weight=1.15,
        action_tip="Practice vectorized merges, groupbys, missing-value handling, and memory optimization.",
    ),
    SkillSpec(
        "NumPy",
        "Data & Analytics",
        ("numpy", "np"),
        prerequisites=("Python",),
        core_weight=1.1,
        action_tip="Replace slow Python loops with broadcasting and vectorized matrix operations.",
    ),
    SkillSpec(
        "SciPy",
        "Data & Analytics",
        ("scipy",),
        prerequisites=("NumPy", "Statistics"),
        core_weight=0.9,
        action_tip="Use scipy.stats hypothesis tests and sparse matrix utilities for large TF-IDF data.",
    ),
    SkillSpec(
        "Statistics",
        "Data & Analytics",
        ("statistical analysis", "probability", "hypothesis testing", "bayesian statistics", "inferential statistics"),
        core_weight=1.2,
        action_tip="Review confidence intervals, p-values, bias-variance tradeoff, and distributions.",
    ),
    SkillSpec(
        "Linear Algebra",
        "Data & Analytics",
        ("matrix algebra", "svd", "eigenvalues"),
        core_weight=1.1,
        action_tip="Connect dot products, SVD, and cosine similarity directly to ML embeddings.",
    ),
    SkillSpec(
        "A/B Testing",
        "Data & Analytics",
        ("ab testing", "a/b test", "experimentation", "experiment design"),
        prerequisites=("Statistics",),
        core_weight=0.95,
        action_tip="Learn sample-size calculation, guardrails, and multiple-testing corrections.",
    ),
    SkillSpec(
        "Data Visualization",
        "Data & Analytics",
        ("data viz", "dashboarding", "dashboards", "storytelling with data"),
        core_weight=0.95,
        action_tip="Design clear, labeled charts that highlight one takeaway per visual.",
    ),
    SkillSpec(
        "Matplotlib",
        "Data & Analytics",
        ("plt",),
        prerequisites=("Python",),
        core_weight=0.9,
        action_tip="Create publication-grade subplots with clean axes, annotations, and error bars.",
    ),
    SkillSpec(
        "Seaborn",
        "Data & Analytics",
        ("sns",),
        prerequisites=("Matplotlib", "Pandas"),
        core_weight=0.85,
        action_tip="Use Seaborn for exploratory distributions, correlation heatmaps, and pairplots.",
    ),
    SkillSpec(
        "Tableau",
        "Data & Analytics",
        ("tableau desktop", "tableau server"),
        prerequisites=("Data Visualization", "SQL"),
        core_weight=0.95,
        action_tip="Publish an interactive KPI dashboard with calculated fields and filters.",
    ),
    SkillSpec(
        "Power BI",
        "Data & Analytics",
        ("powerbi", "pbi", "dax"),
        prerequisites=("Data Visualization", "SQL"),
        core_weight=0.95,
        action_tip="Model a star schema and write core DAX measures in Power BI Desktop.",
    ),
    SkillSpec(
        "Excel",
        "Data & Analytics",
        ("microsoft excel", "ms excel", "pivot tables", "spreadsheets"),
        core_weight=0.85,
        action_tip="Master XLOOKUP, pivot tables, and quick exploratory sanity checks.",
    ),
    SkillSpec(
        "Apache Spark",
        "Data & Analytics",
        ("pyspark", "spark", "spark sql"),
        prerequisites=("Python", "SQL"),
        core_weight=1.05,
        action_tip="Write a PySpark DataFrame ETL job focusing on partitioning and avoiding shuffles.",
    ),
    SkillSpec(
        "Apache Airflow",
        "Data & Analytics",
        ("airflow",),
        prerequisites=("Python", "ETL"),
        core_weight=1.0,
        action_tip="Author an idempotent DAG with retries, task dependencies, and data quality checks.",
    ),
    SkillSpec(
        "ETL",
        "Data & Analytics",
        ("elt", "data pipelines", "data pipeline", "data engineering", "data ingestion"),
        prerequisites=("SQL", "Python"),
        core_weight=1.1,
        action_tip="Build an incremental pipeline with schema validation and dead-letter error handling.",
    ),
    SkillSpec(
        "dbt",
        "Data & Analytics",
        ("data build tool",),
        prerequisites=("SQL",),
        core_weight=0.95,
        action_tip="Create staging/mart SQL models with dbt tests and lineage documentation.",
    ),
    SkillSpec(
        "Apache Kafka",
        "Data & Analytics",
        ("kafka", "event streaming"),
        core_weight=0.95,
        action_tip="Build a simple producer/consumer streaming app and inspect consumer lag.",
    ),
    # --- Web & Frontend ---
    SkillSpec(
        "React",
        "Web & Frontend",
        ("react.js", "reactjs", "react js"),
        prerequisites=("JavaScript", "HTML", "CSS"),
        core_weight=1.1,
        action_tip="Build a stateful UI using hooks, custom hooks, and clean component composition.",
    ),
    SkillSpec(
        "Next.js",
        "Web & Frontend",
        ("nextjs", "next js"),
        prerequisites=("React", "TypeScript"),
        core_weight=1.0,
        action_tip="Practice App Router data fetching, SSR vs static rendering, and API routes.",
    ),
    SkillSpec(
        "Vue.js",
        "Web & Frontend",
        ("vue", "vuejs"),
        prerequisites=("JavaScript", "HTML", "CSS"),
        core_weight=0.9,
        action_tip="Build a small CRUD interface with Vue 3 Composition API.",
    ),
    SkillSpec(
        "Angular",
        "Web & Frontend",
        ("angularjs", "angular.js"),
        prerequisites=("TypeScript", "HTML", "CSS"),
        core_weight=0.9,
        action_tip="Learn standalone components, RxJS observables, and dependency injection.",
    ),
    SkillSpec(
        "Tailwind CSS",
        "Web & Frontend",
        ("tailwindcss", "tailwind"),
        prerequisites=("CSS",),
        core_weight=0.8,
        action_tip="Style a responsive dashboard quickly using utility classes and design tokens.",
    ),
    # --- Backend & APIs ---
    SkillSpec(
        "Node.js",
        "Backend & APIs",
        ("nodejs", "node js", "node"),
        prerequisites=("JavaScript",),
        core_weight=1.05,
        action_tip="Create a REST API with Express, input validation, and structured error handling.",
    ),
    SkillSpec(
        "Express.js",
        "Backend & APIs",
        ("expressjs", "express js", "express"),
        prerequisites=("Node.js",),
        core_weight=0.9,
        action_tip="Add middleware for logging, validation, and centralized error responses.",
    ),
    SkillSpec(
        "FastAPI",
        "Backend & APIs",
        ("fast api",),
        prerequisites=("Python", "REST APIs"),
        core_weight=1.05,
        action_tip="Serve an ML model with Pydantic schemas, OpenAPI docs, and pytest TestClient.",
    ),
    SkillSpec(
        "Flask",
        "Backend & APIs",
        ("flask api",),
        prerequisites=("Python", "REST APIs"),
        core_weight=0.95,
        action_tip="Build a blueprint-structured web API with configuration separation.",
    ),
    SkillSpec(
        "Django",
        "Backend & APIs",
        ("django rest framework", "drf"),
        prerequisites=("Python", "SQL"),
        core_weight=1.0,
        action_tip="Build a data-backed API using Django ORM migrations and serializers.",
    ),
    SkillSpec(
        "Spring Boot",
        "Backend & APIs",
        ("springboot", "spring framework"),
        prerequisites=("Java", "REST APIs"),
        core_weight=1.0,
        action_tip="Build a layered controller/service/repository microservice with JUnit tests.",
    ),
    SkillSpec(
        "REST APIs",
        "Backend & APIs",
        ("rest api", "restful", "restful apis", "restful api", "web apis", "api design", "api development"),
        core_weight=1.15,
        action_tip="Practice resource modeling, HTTP status codes, pagination, and OpenAPI specs.",
    ),
    SkillSpec(
        "GraphQL",
        "Backend & APIs",
        ("gql",),
        prerequisites=("REST APIs",),
        core_weight=0.9,
        action_tip="Design a small GraphQL schema with resolvers and N+1 query batching.",
    ),
    SkillSpec(
        "Microservices",
        "Backend & APIs",
        ("microservice architecture", "distributed systems"),
        prerequisites=("REST APIs", "Docker"),
        core_weight=1.0,
        action_tip="Study service boundaries, retries, timeouts, idempotency, and observability.",
    ),
    # --- Databases ---
    SkillSpec(
        "PostgreSQL",
        "Databases",
        ("postgres", "psql", "pg", "postgresql db"),
        prerequisites=("SQL",),
        core_weight=1.1,
        action_tip="Practice schema normalization, B-tree/GIN indexes, and EXPLAIN ANALYZE.",
    ),
    SkillSpec(
        "MySQL",
        "Databases",
        ("mariadb",),
        prerequisites=("SQL",),
        core_weight=0.95,
        action_tip="Design relational tables with foreign keys, transactions, and query tuning.",
    ),
    SkillSpec(
        "SQLite",
        "Databases",
        ("sqlite3",),
        prerequisites=("SQL",),
        core_weight=0.8,
        action_tip="Use SQLite for lightweight local prototyping and unit-test fixtures.",
    ),
    SkillSpec(
        "MongoDB",
        "Databases",
        ("mongo", "mongoose"),
        core_weight=0.95,
        action_tip="Model document schemas and write aggregation pipelines in MongoDB.",
    ),
    SkillSpec(
        "Redis",
        "Databases",
        ("redis cache",),
        core_weight=0.9,
        action_tip="Use Redis for caching, TTL management, and rate limiting in a sample API.",
    ),
    SkillSpec(
        "Snowflake",
        "Databases",
        ("snowflake db", "snowflake warehouse"),
        prerequisites=("SQL",),
        core_weight=0.95,
        action_tip="Learn virtual warehouses, clustering, and cost-aware SQL analytics.",
    ),
    SkillSpec(
        "BigQuery",
        "Databases",
        ("google bigquery", "bq"),
        prerequisites=("SQL",),
        core_weight=0.95,
        action_tip="Practice partitioned tables and cost-efficient analytical SQL queries.",
    ),
    # --- Cloud & DevOps ---
    SkillSpec(
        "Amazon Web Services",
        "Cloud & DevOps",
        ("aws", "amazon web service", "ec2", "s3", "sagemaker", "aws lambda"),
        core_weight=1.15,
        action_tip="Deploy a small app using S3, EC2/Lambda, and least-privilege IAM roles.",
    ),
    SkillSpec(
        "Google Cloud Platform",
        "Cloud & DevOps",
        ("gcp", "google cloud", "vertex ai", "cloud run"),
        core_weight=1.05,
        action_tip="Containerize an API and deploy it to Cloud Run with GCS storage.",
    ),
    SkillSpec(
        "Microsoft Azure",
        "Cloud & DevOps",
        ("azure", "azure ml", "azure devops"),
        core_weight=1.0,
        action_tip="Explore Azure App Service, Blob Storage, and managed SQL resources.",
    ),
    SkillSpec(
        "Docker",
        "Cloud & DevOps",
        ("containerization", "containers", "dockerfile", "docker compose", "docker-compose"),
        prerequisites=("Linux",),
        core_weight=1.15,
        action_tip="Write a multi-stage Dockerfile with slim base images and reproducible builds.",
    ),
    SkillSpec(
        "Kubernetes",
        "Cloud & DevOps",
        ("k8s", "helm", "eks", "gke"),
        prerequisites=("Docker", "Linux"),
        core_weight=1.05,
        action_tip="Run a local cluster (kind/minikube) with Deployments, Services, and readiness probes.",
    ),
    SkillSpec(
        "Terraform",
        "Cloud & DevOps",
        ("iac", "infrastructure as code"),
        prerequisites=("Amazon Web Services",),
        core_weight=0.95,
        action_tip="Provision a minimal cloud sandbox using declarative Terraform modules.",
    ),
    SkillSpec(
        "CI/CD",
        "Cloud & DevOps",
        ("ci cd", "continuous integration", "continuous deployment", "continuous delivery", "github actions", "gitlab ci", "jenkins"),
        prerequisites=("Git",),
        core_weight=1.05,
        action_tip="Set up a GitHub Actions workflow that runs linting, tests, and builds on every PR.",
    ),
    SkillSpec(
        "Linux",
        "Cloud & DevOps",
        ("unix", "ubuntu", "debian", "centos", "command line"),
        core_weight=1.05,
        action_tip="Get comfortable with processes, permissions, SSH, pipes, and systemd logs.",
    ),
    # --- Software Engineering ---
    SkillSpec(
        "Git",
        "Software Engineering",
        ("github", "gitlab", "bitbucket", "version control"),
        core_weight=1.15,
        action_tip="Practice feature branches, clean commit messages, interactive rebase, and PR reviews.",
    ),
    SkillSpec(
        "Unit Testing",
        "Software Engineering",
        ("pytest", "unittest", "jest", "junit", "automated testing", "tdd", "test-driven development", "unit test", "unit tests"),
        core_weight=1.1,
        action_tip="Write fast unit tests covering edge cases, boundary conditions, and error paths.",
    ),
    SkillSpec(
        "System Design",
        "Software Engineering",
        ("software architecture", "scalability", "high availability", "design patterns"),
        core_weight=1.05,
        action_tip="Practice sketching trade-offs for caching, queues, sharding, and failure modes.",
    ),
    SkillSpec(
        "Data Structures & Algorithms",
        "Software Engineering",
        ("dsa", "data structures", "algorithms", "complexity analysis", "big-o"),
        core_weight=1.1,
        action_tip="Review trees, graphs, hash maps, dynamic programming, and time/space analysis.",
    ),
    SkillSpec(
        "Agile",
        "Software Engineering",
        ("scrum", "kanban", "sprint planning", "jira"),
        core_weight=0.75,
        action_tip="Document user stories, acceptance criteria, and retro notes in a team repo.",
    ),
    SkillSpec(
        "Streamlit",
        "Web & Frontend",
        ("streamlit app",),
        prerequisites=("Python",),
        core_weight=0.8,
        action_tip="Build a quick interactive ML demo dashboard using Streamlit widgets and caching.",
    ),
    # --- Soft Skills ---
    SkillSpec(
        "Communication",
        "Soft Skills",
        ("technical communication", "written communication", "verbal communication", "presentation skills", "stakeholder communication"),
        core_weight=0.8,
        action_tip="Summarize technical work in concise READMEs and crisp 2-minute architecture demos.",
    ),
    SkillSpec(
        "Collaboration",
        "Soft Skills",
        ("teamwork", "cross-functional", "cross functional", "pair programming", "mentoring"),
        core_weight=0.75,
        action_tip="Highlight concrete PR reviews, shared design docs, and team outcomes.",
    ),
    SkillSpec(
        "Problem Solving",
        "Soft Skills",
        ("analytical thinking", "critical thinking", "troubleshooting", "debugging"),
        core_weight=0.8,
        action_tip="Use structured STAR stories emphasizing root-cause analysis and measurable impact.",
    ),
)


# Lookup tables built once at import time.
SKILL_BY_NAME: dict[str, SkillSpec] = {spec.canonical: spec for spec in SKILL_SPECS}
SKILL_CATEGORY: dict[str, str] = {spec.canonical: spec.category for spec in SKILL_SPECS}

# Lowercase alias -> canonical name
LOWER_ALIAS_TO_CANONICAL: dict[str, str] = {}
# Case-sensitive alias -> canonical name (for short ambiguous words like "Go", "R", "TF")
EXACT_ALIAS_TO_CANONICAL: dict[str, str] = {}

for _spec in SKILL_SPECS:
    _cs_set = set(_spec.case_sensitive_aliases)
    if _spec.canonical not in _cs_set:
        LOWER_ALIAS_TO_CANONICAL[_spec.canonical.lower()] = _spec.canonical
    for _alias in _spec.aliases:
        LOWER_ALIAS_TO_CANONICAL[_alias.lower()] = _spec.canonical
    for _cs_alias in _spec.case_sensitive_aliases:
        EXACT_ALIAS_TO_CANONICAL[_cs_alias] = _spec.canonical

# Reverse prerequisite graph: skill -> skills that depend on it.
SKILL_UNLOCKS: dict[str, list[str]] = {spec.canonical: [] for spec in SKILL_SPECS}
for _spec in SKILL_SPECS:
    for _prereq in _spec.prerequisites:
        if _prereq in SKILL_UNLOCKS:
            SKILL_UNLOCKS[_prereq].append(_spec.canonical)


def get_skill_spec(canonical_name: str) -> SkillSpec | None:
    """Return metadata for a canonical skill name, if present in the taxonomy."""
    return SKILL_BY_NAME.get(canonical_name)
