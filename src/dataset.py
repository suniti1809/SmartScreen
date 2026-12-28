"""Dataset loader supporting both standard Kaggle Resume Dataset CSVs and a built-in benchmark."""

from __future__ import annotations

import random
from pathlib import Path
import pandas as pd

CATEGORY_BLUEPRINTS: dict[str, dict[str, list[str]]] = {
    "Data Science": {
        "titles": [
            "Data Scientist", "Senior Data Scientist", "Machine Learning Engineer",
            "NLP Engineer", "Applied Scientist",
        ],
        "core_skills": [
            "python", "sql", "machine learning", "scikit-learn", "pandas", "numpy",
            "statistics", "feature engineering", "data visualization",
        ],
        "bonus_skills": [
            "deep learning", "nlp", "pytorch", "tensorflow", "xgboost", "transformers",
            "bert", "llms", "spacy", "mlflow", "model deployment", "a/b testing",
            "time series", "aws", "docker", "matplotlib", "seaborn", "faiss",
        ],
        "summaries": [
            "Results-driven professional building predictive models, NLP pipelines, and experimentation frameworks.",
            "Analytical specialist focused on turning unstructured text and tabular datasets into production ML systems.",
            "End-to-end modeling practitioner experienced in feature engineering, cross-validation, and model monitoring.",
        ],
        "projects": [
            "Built a resume screening and semantic ranking pipeline using TF-IDF, Sentence-BERT, and cosine similarity.",
            "Developed a customer churn prediction model with XGBoost improving retention campaign ROI by 18%.",
            "Trained a transformer-based sentiment classifier on 200k support tickets achieving 0.91 macro F1.",
            "Designed an A/B testing framework and automated KPI dashboards for product pricing experiments.",
            "Implemented a RAG document Q&A prototype using embeddings, FAISS vector search, and Python.",
            "Forecasted regional demand with time series models reducing inventory stockouts by 14%.",
        ],
    },
    "Web Development": {
        "titles": [
            "Full Stack Developer", "Frontend Engineer", "React Developer",
            "Backend Developer", "Software Engineer - Web",
        ],
        "core_skills": [
            "javascript", "typescript", "react", "html", "css", "node.js",
            "rest api", "git", "sql",
        ],
        "bonus_skills": [
            "next.js", "tailwind css", "redux", "express", "postgresql", "mongodb",
            "redis", "docker", "graphql", "webpack", "pytest", "aws", "ci/cd", "fastapi", "django",
        ],
        "summaries": [
            "Full stack engineer delivering responsive web applications, accessible UIs, and scalable REST APIs.",
            "Frontend-leaning developer passionate about React performance, component libraries, and modern CSS.",
            "Product-minded web engineer experienced across relational databases, authentication, and cloud deploys.",
        ],
        "projects": [
            "Architected a SaaS analytics dashboard in React, TypeScript, and Tailwind CSS serving 25k monthly users.",
            "Built RESTful microservices with Node.js, Express, and PostgreSQL with 99.9% uptime.",
            "Migrated legacy frontend to Next.js improving Largest Contentful Paint by 42%.",
            "Implemented OAuth2/JWT authentication, role-based access control, and Redis caching for API speedups.",
            "Created an automated end-to-end CI/CD pipeline on GitHub Actions with Docker containerization.",
            "Developed an interactive job portal supporting resume uploads, filtering, and real-time status updates.",
        ],
    },
    "Java Developer": {
        "titles": [
            "Java Backend Engineer", "Senior Java Developer", "Spring Boot Engineer",
            "Software Engineer - Java", "Enterprise Java Developer",
        ],
        "core_skills": [
            "java", "spring boot", "rest api", "sql", "microservices", "git", "junit",
        ],
        "bonus_skills": [
            "postgresql", "mysql", "oracle", "kafka", "redis", "docker", "kubernetes",
            "aws", "jenkins", "ci/cd", "agile", "jira", "elasticsearch", "linux",
        ],
        "summaries": [
            "Backend engineer specializing in high-throughput Java and Spring Boot distributed systems.",
            "Enterprise developer focused on clean architecture, resilient microservices, and SQL tuning.",
            "Experienced Java engineer delivering fault-tolerant payment and order-processing APIs.",
        ],
        "projects": [
            "Designed Spring Boot microservices handling 10k requests per second with Kafka event streaming.",
            "Optimized Oracle and PostgreSQL queries cutting p95 API latency from 480ms to 110ms.",
            "Implemented automated unit and integration test suites using JUnit achieving 88% coverage.",
            "Containerized legacy Java applications with Docker and orchestrated deployments on Kubernetes.",
            "Integrated Redis distributed caching and circuit breakers for high-availability checkout flows.",
            "Migrated monolithic billing module into modular REST APIs with CI/CD pipelines in Jenkins.",
        ],
    },
    "Data Engineering": {
        "titles": [
            "Data Engineer", "Senior Data Engineer", "ETL Developer",
            "Analytics Engineer", "Big Data Engineer",
        ],
        "core_skills": [
            "python", "sql", "etl", "spark", "airflow", "data warehousing", "postgresql",
        ],
        "bonus_skills": [
            "kafka", "hadoop", "dbt", "snowflake", "bigquery", "redshift", "aws",
            "gcp", "docker", "linux", "ci/cd", "scala", "mongodb", "tableau",
        ],
        "summaries": [
            "Data engineer building reliable batch and streaming pipelines for analytics and ML platforms.",
            "Platform-oriented specialist experienced in cloud data warehouses, orchestration, and data quality.",
            "Engineer skilled at transforming raw operational logs into governed, query-optimized datasets.",
        ],
        "projects": [
            "Built incremental PySpark and Airflow ETL pipelines processing 2 TB of daily clickstream events.",
            "Designed a dimensional Snowflake warehouse using dbt with automated schema and freshness tests.",
            "Implemented real-time CDC ingestion with Kafka and AWS Lambda cutting data lag to under 2 minutes.",
            "Optimized BigQuery partitioning and clustering reducing monthly analytics compute costs by 31%.",
            "Created data lineage monitoring and SLA alerting dashboards for 40+ production DAGs.",
            "Migrated on-prem Hadoop batch jobs to cloud-native Spark on AWS EMR.",
        ],
    },
    "DevOps Engineer": {
        "titles": [
            "DevOps Engineer", "Site Reliability Engineer", "Cloud Infrastructure Engineer",
            "Platform Engineer", "Build and Release Engineer",
        ],
        "core_skills": [
            "aws", "docker", "kubernetes", "terraform", "ci/cd", "linux", "git", "bash",
        ],
        "bonus_skills": [
            "azure", "gcp", "ansible", "jenkins", "github actions", "prometheus",
            "grafana", "nginx", "python", "network security", "elasticsearch", "redis",
        ],
        "summaries": [
            "Infrastructure engineer automating cloud provisioning, container orchestration, and observability.",
            "SRE focused on reliability, incident response, zero-downtime deployments, and infrastructure as code.",
            "DevOps practitioner streamlining developer velocity through repeatable CI/CD and GitOps workflows.",
        ],
        "projects": [
            "Provisioned multi-region AWS EKS clusters and VPC networking using modular Terraform scripts.",
            "Built GitHub Actions CI/CD workflows reducing deployment lead time from 2 hours to 9 minutes.",
            "Deployed Prometheus and Grafana observability stacks with SLO burn-rate alerting.",
            "Hardened Linux server fleets and automated configuration drift remediation via Ansible.",
            "Cut Kubernetes cloud spend by 27% using horizontal pod autoscaling and spot instances.",
            "Designed blue-green release pipelines with automated smoke tests and rollback triggers.",
        ],
    },
    "Data Analyst": {
        "titles": [
            "Data Analyst", "Business Intelligence Analyst", "Product Analyst",
            "Senior Data Analyst", "Reporting Analyst",
        ],
        "core_skills": [
            "sql", "excel", "tableau", "power bi", "data visualization", "statistics",
        ],
        "bonus_skills": [
            "python", "pandas", "matplotlib", "seaborn", "plotly", "looker",
            "a/b testing", "bigquery", "snowflake", "etl", "kpi tracking", "r",
        ],
        "summaries": [
            "Detail-oriented analyst translating complex business datasets into clear executive dashboards.",
            "BI specialist skilled in SQL modeling, cohort analysis, and stakeholder storytelling.",
            "Analytical partner driving product and revenue decisions through metrics and experimentation.",
        ],
        "projects": [
            "Built executive Tableau and Power BI dashboards tracking revenue, retention, and funnel conversion.",
            "Automated weekly SQL and Excel pivot-table reports saving operations teams 12 hours per week.",
            "Conducted cohort and A/B test analyses identifying onboarding tweaks that lifted activation by 9%.",
            "Partnered with marketing to optimize channel attribution using SQL and Python notebooks.",
            "Defined company-wide KPI definitions and data dictionaries for self-serve BI adoption.",
            "Audited billing tables to uncover $180k in annual reporting discrepancies.",
        ],
    },
    "Cybersecurity": {
        "titles": [
            "Cybersecurity Analyst", "Security Engineer", "SOC Analyst",
            "Penetration Tester", "Information Security Specialist",
        ],
        "core_skills": [
            "network security", "siem", "incident response", "linux", "cryptography", "owasp",
        ],
        "bonus_skills": [
            "penetration testing", "wireshark", "iam", "compliance", "python", "bash",
            "aws", "docker", "kubernetes", "rest api",
        ],
        "summaries": [
            "Security engineer protecting cloud and enterprise networks through proactive threat detection.",
            "AppSec and SOC specialist experienced in vulnerability assessments, SIEM tuning, and incident response.",
            "Information security practitioner aligning engineering controls with ISO 27001 and SOC 2 standards.",
        ],
        "projects": [
            "Tuned Splunk SIEM correlation rules cutting false-positive security alerts by 45%.",
            "Performed OWASP Top 10 penetration tests on web APIs and led remediation with dev teams.",
            "Implemented AWS IAM least-privilege policies, KMS encryption, and automated secret scanning.",
            "Led incident response tabletop exercises and authored phishing containment playbooks.",
            "Analyzed packet captures with Wireshark to isolate lateral movement anomalies.",
            "Supported SOC 2 Type II readiness through automated compliance evidence collection.",
        ],
    },
    "UI/UX Designer": {
        "titles": [
            "UI/UX Designer", "Product Designer", "UX Researcher",
            "Interaction Designer", "Senior Product Designer",
        ],
        "core_skills": [
            "figma", "ui/ux", "design systems", "stakeholder management", "agile",
        ],
        "bonus_skills": [
            "adobe xd", "html", "css", "jira", "kpi tracking", "a/b testing",
            "product management", "react",
        ],
        "summaries": [
            "Human-centered designer crafting intuitive web and mobile workflows backed by user research.",
            "Product designer building scalable Figma design systems with strong WCAG accessibility focus.",
            "Cross-functional designer collaborating closely with PMs and engineers from discovery to launch.",
        ],
        "projects": [
            "Redesigned the B2B onboarding experience in Figma boosting task completion rates by 28%.",
            "Created a tokenized component design system improving handoff speed between design and engineering.",
            "Conducted moderated usability interviews and synthesis workshops across 30+ target customers.",
            "Partnered with frontend engineers to audit and resolve WCAG AA contrast and keyboard issues.",
            "Prototyped mobile checkout flows and validated design variants via A/B experimentation.",
            "Mapped end-to-end customer journeys to reduce support ticket volume for key workflows.",
        ],
    },
    "Mobile Developer": {
        "titles": [
            "Android Developer", "iOS Developer", "Flutter Developer",
            "Mobile Application Engineer", "React Native Developer",
        ],
        "core_skills": [
            "android", "kotlin", "git", "rest api", "firebase",
        ],
        "bonus_skills": [
            "ios", "swift", "flutter", "react native", "typescript", "javascript",
            "java", "ci/cd", "agile", "jira", "sqlite",
        ],
        "summaries": [
            "Mobile engineer shipping smooth, offline-first consumer apps on Android and cross-platform stacks.",
            "Product-focused developer experienced in responsive layouts, state management, and release automation.",
            "App engineer committed to crash-free performance, accessibility, and clean MVVM architecture.",
        ],
        "projects": [
            "Built a Kotlin and Jetpack Compose e-commerce app with offline caching and push notifications.",
            "Launched a cross-platform Flutter companion app achieving a 4.7-star rating with 100k downloads.",
            "Integrated Firebase Analytics, Crashlytics, and remote config flags for phased rollouts.",
            "Reduced mobile app cold-start latency by 35% through lazy initialization and image caching.",
            "Implemented React Native checkout screens wired to RESTful payment and inventory endpoints.",
            "Set up automated Play Store and TestFlight beta builds via CI/CD pipelines.",
        ],
    },
    "HR": {
        "titles": [
            "HR Specialist", "Technical Recruiter", "Talent Acquisition Partner",
            "HR Business Partner", "People Operations Specialist",
        ],
        "core_skills": [
            "recruitment", "hris", "stakeholder management", "kpi tracking", "excel",
        ],
        "bonus_skills": [
            "crm", "agile", "jira", "data visualization", "power bi", "compliance",
        ],
        "summaries": [
            "People operations partner leading full-cycle technical recruiting, onboarding, and employee engagement.",
            "Data-informed HR specialist focused on structured hiring, retention metrics, and fair evaluation.",
            "Collaborative talent acquisition lead partnering with hiring managers across engineering and product.",
        ],
        "projects": [
            "Managed end-to-end hiring for 35+ engineering roles reducing average time-to-hire by 22%.",
            "Implemented structured interview rubrics and blind resume screening pilots to reduce bias.",
            "Administered Workday HRIS workflows, payroll audits, and quarterly compliance checks.",
            "Built recruiting funnel dashboards in Excel and Power BI tracking offer acceptance rates.",
            "Redesigned 90-day onboarding programs increasing new-hire satisfaction scores by 19%.",
            "Partnered with legal and leadership on workplace policies, benefits, and employee relations.",
        ],
    },
}

_NAMES = [
    "Aarav Sharma", "Priya Nair", "Rohan Verma", "Ananya Iyer", "Kabir Mehta",
    "Sneha Kulkarni", "Vikram Singh", "Meera Patel", "Arjun Reddy", "Neha Gupta",
    "David Chen", "Sarah Jenkins", "Michael Brooks", "Aisha Khan", "Daniel Okafor",
    "Emily Rodriguez", "Riya Chatterjee", "Karthik Rao", "Zoya Ahmed", "Liam Patel",
]

_COLLEGES = [
    "MNNIT Allahabad", "IIT Kanpur", "NIT Trichy", "BITS Pilani",
    "Delhi Technological University", "VIT Vellore", "SRM Institute",
    "State Engineering College", "Pune Institute of Computer Technology",
    "National College of Engineering",
]

_CITIES = [
    "Bengaluru", "Hyderabad", "Pune", "Noida", "Gurugram",
    "Chennai", "Mumbai", "Prayagraj", "Kolkata", "Remote",
]


def generate_benchmark_dataset(
    samples_per_category: int = 35,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic multi-category resume dataset for out-of-the-box training & demos."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for category, bp in CATEGORY_BLUEPRINTS.items():
        for i in range(samples_per_category):
            name = rng.choice(_NAMES)
            college = rng.choice(_COLLEGES)
            city = rng.choice(_CITIES)
            years = rng.randint(1, 9)
            title = rng.choice(bp["titles"])
            summary = rng.choice(bp["summaries"])

            # Include most core skills + subset of bonus skills for realistic variance
            k_core = max(4, len(bp["core_skills"]) - rng.randint(0, 2))
            chosen_core = rng.sample(bp["core_skills"], k=k_core)
            k_bonus = rng.randint(3, min(7, len(bp["bonus_skills"])))
            chosen_bonus = rng.sample(bp["bonus_skills"], k=k_bonus)

            # Occasionally mix in 1 cross-domain skill (realistic resumes aren't 100% pure)
            cross_pool = ["python", "sql", "git", "agile", "docker", "excel", "jira", "stakeholder management"]
            extra_cross = [s for s in rng.sample(cross_pool, k=1) if s not in chosen_core and s not in chosen_bonus]

            all_skills = chosen_core + chosen_bonus + extra_cross
            rng.shuffle(all_skills)
            selected_projects = rng.sample(bp["projects"], k=rng.randint(2, 4))

            email_slug = name.lower().replace(" ", ".")
            phone = f"+91-98{rng.randint(10000000, 99999999)}"
            grad_year = 2026 - years

            resume_text = (
                f"{name}\n"
                f"{title} | {city} | {email_slug}@example.com | {phone}\n"
                f"LinkedIn: https://linkedin.com/in/{email_slug.replace('.', '-')}\n\n"
                f"SUMMARY\n"
                f"{summary} {years}+ years of hands-on experience delivering measurable outcomes.\n\n"
                f"TECHNICAL SKILLS\n"
                f"{', '.join(s.title() if len(s) > 3 else s.upper() for s in all_skills)}\n\n"
                f"EXPERIENCE & PROJECTS\n"
                + "\n".join(f"- {proj}" for proj in selected_projects)
                + f"\n\nEDUCATION\n"
                f"B.Tech in Computer Science & Engineering, {college} ({grad_year})\n"
            )

            rows.append(
                {
                    "resume_id": f"{category.lower().replace(' ', '_').replace('/', '_')}_{i+1:03d}",
                    "Category": category,
                    "Resume": resume_text,
                }
            )

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_resume_dataset(csv_path: str | Path | None = None, samples_per_category: int = 35) -> pd.DataFrame:
    """Load a Kaggle Resume Dataset CSV if provided/present, otherwise generate the built-in benchmark."""
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
        # Normalize column names across common Kaggle variants
        col_map: dict[str, str] = {}
        for col in df.columns:
            lower = col.strip().lower()
            if lower in {"category", "label", "job_category", "role"}:
                col_map[col] = "Category"
            elif lower in {"resume", "resume_str", "text", "content"}:
                col_map[col] = "Resume"
        df = df.rename(columns=col_map)
        if "Category" not in df.columns or "Resume" not in df.columns:
            raise ValueError(
                f"Dataset must contain Category and Resume columns (found: {list(df.columns)})"
            )
        df = df[["Category", "Resume"]].dropna()
        df["Category"] = df["Category"].astype(str).str.strip()
        df["Resume"] = df["Resume"].astype(str)
        df = df[df["Resume"].str.strip().str.len() > 30].reset_index(drop=True)
        return df

    return generate_benchmark_dataset(samples_per_category=samples_per_category)


def save_benchmark_csv(output_path: str | Path, samples_per_category: int = 35, seed: int = 42) -> Path:
    """Generate and persist the built-in benchmark dataset to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_benchmark_dataset(samples_per_category=samples_per_category, seed=seed)
    df.to_csv(path, index=False, encoding="utf-8")
    return path
