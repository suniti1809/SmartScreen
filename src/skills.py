"""Curated skills taxonomy with aliases for robust extraction and skill-gap analysis."""

from __future__ import annotations

# Canonical skill name -> list of lowercase aliases/surface forms
SKILL_TAXONOMY: dict[str, list[str]] = {
    # Programming Languages
    "python": ["python", "python3", "py"],
    "java": ["java", "core java", "j2ee"],
    "javascript": ["javascript", "js", "ecmascript", "es6"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", "c sharp"],
    "c": ["c programming", "ansi c"],
    "go": ["golang", "go lang"],
    "rust": ["rust"],
    "r": ["r programming", "rstudio"],
    "sql": ["sql", "structured query language"],
    "scala": ["scala"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "php": ["php"],
    "ruby": ["ruby", "ruby on rails"],
    "bash": ["bash", "shell scripting", "shell script", "sh"],
    "matlab": ["matlab"],

    # Data Science & Machine Learning
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "cv", "opencv"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "tensorflow": ["tensorflow", "tf"],
    "pytorch": ["pytorch", "torch"],
    "keras": ["keras"],
    "xgboost": ["xgboost", "gradient boosting"],
    "lightgbm": ["lightgbm"],
    "transformers": ["transformers", "huggingface", "hugging face"],
    "bert": ["bert", "sentence-bert", "sbert"],
    "llms": ["llm", "llms", "large language models", "generative ai", "genai", "rag"],
    "spacy": ["spacy"],
    "nltk": ["nltk"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scipy": ["scipy"],
    "statsmodels": ["statsmodels"],
    "feature engineering": ["feature engineering"],
    "model deployment": ["model deployment", "mlops", "mlflow"],
    "a/b testing": ["a/b testing", "ab testing", "hypothesis testing"],
    "statistics": ["statistics", "statistical analysis", "probability", "statistical modeling"],
    "time series": ["time series", "forecasting", "arima"],
    "recommendation systems": ["recommendation systems", "recommender systems"],

    # Data Engineering & Analytics
    "spark": ["apache spark", "pyspark", "spark"],
    "hadoop": ["hadoop", "hdfs", "mapreduce"],
    "airflow": ["apache airflow", "airflow"],
    "kafka": ["apache kafka", "kafka"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines"],
    "dbt": ["dbt"],
    "snowflake": ["snowflake"],
    "bigquery": ["bigquery", "big query"],
    "redshift": ["redshift"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "excel": ["excel", "microsoft excel", "ms excel", "pivot tables", "vlookup"],
    "matplotlib": ["matplotlib"],
    "seaborn": ["seaborn"],
    "plotly": ["plotly"],
    "looker": ["looker"],
    "data visualization": ["data visualization", "dashboards", "reporting"],
    "data warehousing": ["data warehouse", "data warehousing"],

    # Databases
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "sqlite": ["sqlite"],
    "oracle": ["oracle db", "oracle sql", "pl/sql"],
    "sql server": ["sql server", "mssql", "t-sql"],
    "elasticsearch": ["elasticsearch", "elastic search"],
    "cassandra": ["cassandra"],
    "dynamodb": ["dynamodb"],
    "faiss": ["faiss", "vector database", "vector db"],

    # Web & Backend Development
    "react": ["react", "reactjs", "react.js"],
    "next.js": ["next.js", "nextjs"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "tailwind css": ["tailwind", "tailwind css", "tailwindcss"],
    "node.js": ["node.js", "nodejs", "node"],
    "express": ["express", "express.js", "expressjs"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring boot": ["spring boot", "springboot", "spring framework"],
    "rest api": ["rest api", "restful api", "rest apis", "restful services", "rest"],
    "graphql": ["graphql"],
    "microservices": ["microservices", "microservice architecture"],
    "streamlit": ["streamlit"],
    "redux": ["redux"],
    "webpack": ["webpack", "vite"],
    "selenium": ["selenium"],
    "pytest": ["pytest", "unit testing"],
    "junit": ["junit"],

    # Cloud & DevOps
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "sagemaker"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "docker": ["docker", "containerization", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform", "iac", "infrastructure as code"],
    "ansible": ["ansible"],
    "jenkins": ["jenkins"],
    "github actions": ["github actions"],
    "ci/cd": ["ci/cd", "cicd", "continuous integration", "continuous delivery"],
    "git": ["git", "github", "gitlab", "bitbucket"],
    "linux": ["linux", "unix", "ubuntu"],
    "nginx": ["nginx"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],

    # Mobile Development
    "android": ["android", "android sdk", "jetpack compose"],
    "ios": ["ios", "swiftui", "uikit"],
    "flutter": ["flutter", "dart"],
    "react native": ["react native"],
    "firebase": ["firebase"],

    # Cybersecurity & Networking
    "network security": ["network security", "firewalls", "ids/ips", "vpn"],
    "siem": ["siem", "splunk", "qradar"],
    "penetration testing": ["penetration testing", "pentesting", "ethical hacking", "burp suite"],
    "owasp": ["owasp", "owasp top 10", "sql injection", "xss"],
    "cryptography": ["cryptography", "encryption", "tls", "ssl", "pki"],
    "iam": ["iam", "oauth", "oauth2", "jwt", "sso", "rbac"],
    "wireshark": ["wireshark", "nmap", "metasploit"],
    "incident response": ["incident response", "threat hunting", "soc"],
    "compliance": ["iso 27001", "soc 2", "gdpr", "hipaa"],

    # Design & Product / Management
    "figma": ["figma"],
    "adobe xd": ["adobe xd", "sketch"],
    "ui/ux": ["ui/ux", "ux design", "ui design", "user research", "wireframing", "prototyping"],
    "design systems": ["design systems", "accessibility", "wcag"],
    "agile": ["agile", "scrum", "kanban", "sprint planning"],
    "jira": ["jira", "confluence"],
    "product management": ["product management", "roadmap", "product roadmap", "prd", "user stories"],
    "stakeholder management": ["stakeholder management", "cross-functional collaboration"],
    "kpi tracking": ["kpi", "kpis", "okr", "okrs", "metrics"],

    # HR & Finance / Business
    "recruitment": ["recruitment", "talent acquisition", "sourcing", "interviewing", "onboarding"],
    "hris": ["hris", "workday", "bamboohr", "payroll", "employee relations"],
    "financial modeling": ["financial modeling", "valuation", "dcf", "budgeting", "forecasting"],
    "accounting": ["accounting", "gaap", "reconciliation", "accounts payable", "taxation"],
    "crm": ["crm", "salesforce", "hubspot"],
    "digital marketing": ["seo", "sem", "google analytics", "content marketing", "social media"],
}

# Reverse lookup: lowercase alias -> canonical skill name
ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in SKILL_TAXONOMY.items():
    ALIAS_TO_CANONICAL[_canonical.lower()] = _canonical
    for _alias in _aliases:
        ALIAS_TO_CANONICAL[_alias.lower()] = _canonical

# Optional category grouping for nicer skill-gap visualization
SKILL_GROUPS: dict[str, set[str]] = {
    "Languages": {"python", "java", "javascript", "typescript", "c++", "c#", "c", "go", "rust", "r", "sql", "scala", "kotlin", "swift", "php", "ruby", "bash", "matlab"},
    "ML / AI / NLP": {"machine learning", "deep learning", "nlp", "computer vision", "scikit-learn", "tensorflow", "pytorch", "keras", "xgboost", "lightgbm", "transformers", "bert", "llms", "spacy", "nltk", "pandas", "numpy", "scipy", "statsmodels", "feature engineering", "model deployment", "a/b testing", "statistics", "time series", "recommendation systems"},
    "Data & BI": {"spark", "hadoop", "airflow", "kafka", "etl", "dbt", "snowflake", "bigquery", "redshift", "tableau", "power bi", "excel", "matplotlib", "seaborn", "plotly", "looker", "data visualization", "data warehousing"},
    "Databases": {"postgresql", "mysql", "mongodb", "redis", "sqlite", "oracle", "sql server", "elasticsearch", "cassandra", "dynamodb", "faiss"},
    "Web & Backend": {"react", "next.js", "angular", "vue", "html", "css", "tailwind css", "node.js", "express", "django", "flask", "fastapi", "spring boot", "rest api", "graphql", "microservices", "streamlit", "redux", "webpack", "selenium", "pytest", "junit"},
    "Cloud & DevOps": {"aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins", "github actions", "ci/cd", "git", "linux", "nginx", "prometheus", "grafana"},
    "Mobile": {"android", "ios", "flutter", "react native", "firebase"},
    "Security": {"network security", "siem", "penetration testing", "owasp", "cryptography", "iam", "wireshark", "incident response", "compliance"},
    "Product / Design / Biz": {"figma", "adobe xd", "ui/ux", "design systems", "agile", "jira", "product management", "stakeholder management", "kpi tracking", "recruitment", "hris", "financial modeling", "accounting", "crm", "digital marketing"},
}


def get_skill_group(skill: str) -> str:
    """Return a display group for a canonical skill."""
    for group, members in SKILL_GROUPS.items():
        if skill in members:
            return group
    return "Other"
