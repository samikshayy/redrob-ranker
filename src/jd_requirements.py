"""
Structured representation of the job description and supporting domain
knowledge used to score candidates.

This module is the "deep job understanding" layer: it turns the prose JD
(job_description.md) into a structured set of requirements, disqualifiers,
and weighted skill vocabularies that the rest of the pipeline scores
candidates against. Keeping this as data (rather than scattering magic
strings through the scoring code) is what makes the system auditable --
every number in the final ranking can be traced back to a specific JD
sentence or a specific candidate fact.

Role: Senior AI Engineer -- Founding Team, Redrob AI (Series A).
See job_description.md for the full prose JD this was derived from.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Experience band
# ---------------------------------------------------------------------------
# JD: "Experience Required: 5-9 years (see what we mean by this below)"
# JD explicitly frames this as a soft midpoint, not a hard cutoff:
#   "This is a range, not a requirement... we'll seriously consider
#    candidates outside the band if other signals are strong."
# We therefore score experience with a smooth curve centered on this band
# rather than a hard filter. See features.py: score_experience_fit().
EXPERIENCE_BAND_MIN = 5.0
EXPERIENCE_BAND_MAX = 9.0
EXPERIENCE_IDEAL_MIN = 6.0  # JD "ideal candidate" sketch: 6-8 years total
EXPERIENCE_IDEAL_MAX = 8.0

# ---------------------------------------------------------------------------
# Skill vocabularies
# ---------------------------------------------------------------------------
# Derived two ways: (1) direct reading of job_description.md "Things you
# absolutely need" / "would like" sections, (2) empirical skill-frequency
# analysis of candidates.jsonl, which shows a sharp three-tier frequency
# structure (rare ~1.3-1.4K, mid ~4.7-5.2K, common ~8-12K out of 100K).
# The rare tier maps almost exactly onto the JD's "must have" technical
# vocabulary plus the elite candidate archetype's specific phrasing
# (Text Encoders, Search Backend, Indexing Algorithms, Ranking Systems),
# which is strong evidence these are the deliberately-placed signal skills.

# Core / must-have: embeddings-retrieval, ranking, evaluation, Python.
# JD: "Production experience with embeddings-based retrieval systems...
#      Production experience with vector databases or hybrid search...
#      Strong Python... Hands-on experience designing evaluation
#      frameworks for ranking systems."
CORE_SKILLS = {
    "Python", "PyTorch", "TensorFlow", "scikit-learn",
    "NLP", "Natural Language Processing", "Machine Learning", "Deep Learning",
    "Information Retrieval", "Information Retrieval Systems",
    "Learning to Rank", "Ranking Systems", "Search Infrastructure",
    "Search Backend", "Search & Discovery", "Indexing Algorithms",
    "Text Encoders", "Vector Representations", "BM25",
    "Elasticsearch", "OpenSearch", "Milvus", "Qdrant", "Weaviate", "pgvector",
    "Haystack", "LlamaIndex", "Model Adaptation", "Workflow Orchestration",
    "PEFT", "LoRA", "QLoRA", "Document Processing", "Content Matching",
    "Open-source ML libraries",
}

# Nice-to-have / AI-adjacent: broader modern ML/AI vocabulary the JD lists
# as "things we'd like you to have but won't reject you for", plus the
# general embeddings/LLM/recsys terms that are common in the data's
# mid-frequency tier.
ADJACENT_SKILLS = {
    "LLMs", "RAG", "Embeddings", "Semantic Search", "Vector Search",
    "Sentence Transformers", "Hugging Face Transformers", "LangChain",
    "Prompt Engineering", "Fine-tuning LLMs", "Pinecone", "FAISS",
    "Recommendation Systems", "MLOps", "MLflow", "Kubeflow", "BentoML",
    "Feature Engineering", "Statistical Modeling", "Time Series",
    "Forecasting", "Reinforcement Learning", "Data Science",
    # CV/speech terms are real ML skills but the JD explicitly flags
    # vision/speech-only backgrounds as a soft disqualifier -- they count
    # for *some* general ML credibility but much less than IR/ranking terms.
    "Computer Vision", "Image Classification", "Object Detection", "CNN",
    "YOLO", "OpenCV", "GANs", "Diffusion Models", "Speech Recognition",
    "ASR", "TTS",
}

# Generic / filler vocabulary: standard SWE and non-technical business
# skills. Present in essentially every off-domain profile in the dataset
# as keyword-stuffing filler. Contribute ~nothing to AI/ML fit.
GENERIC_SKILLS = {
    "AWS", "Accounting", "Agile", "Airflow", "Angular", "Apache Beam",
    "Apache Flink", "Azure", "BigQuery", "CI/CD", "CSS", "Content Writing",
    "Data Pipelines", "Databricks", "Django", "Docker", "ETL", "Excel",
    "FastAPI", "Figma", "Flask", "GCP", "Go", "GraphQL", "HTML", "Hadoop",
    "Illustrator", "Java", "JavaScript", "Kafka", "Kubernetes", "Marketing",
    "Microservices", "MongoDB", "Next.js", "Node.js", "Photoshop",
    "PostgreSQL", "PowerPoint", "Project Management", "REST APIs", "React",
    "Redis", "Redux", "Rust", "SAP", "SEO", "SQL", "Sales", "Salesforce CRM",
    "Scrum", "Six Sigma", "Snowflake", "Spark", "Spring Boot", "Tailwind",
    "Tally", "Terraform", "TypeScript", "Vue.js", "Webpack", "dbt", "gRPC",
}

SKILL_WEIGHTS = {}
SKILL_WEIGHTS.update({s: 1.0 for s in CORE_SKILLS})
SKILL_WEIGHTS.update({s: 0.5 for s in ADJACENT_SKILLS})
SKILL_WEIGHTS.update({s: 0.05 for s in GENERIC_SKILLS})
DEFAULT_SKILL_WEIGHT = 0.1  # unseen / unlisted skill name

# ---------------------------------------------------------------------------
# Title taxonomy
# ---------------------------------------------------------------------------
# Empirically there are exactly 47 distinct current_title values in the
# pool. They fall into four clear tiers by both frequency and semantic
# distance from the JD (ranking / retrieval / search / applied ML).
#
#   Tier A (target):    the titles the JD is actually describing.
#   Tier B (plausible):  generic ML/AI/data titles, real candidates but
#                         not yet specialized in IR/ranking.
#   Tier C (adjacent):    general software engineering -- could plausibly
#                         transition in, much weaker signal.
#   Tier D (off-domain):  business/ops/non-technical roles. The JD's own
#                         "trap" warning: high skill-keyword overlap is
#                         possible here but the title itself disqualifies.
TITLE_TIER_A = {
    "Lead AI Engineer", "Staff Machine Learning Engineer",
    "Senior Machine Learning Engineer", "Senior AI Engineer",
    "Senior Applied Scientist", "Senior NLP Engineer",
    "Recommendation Systems Engineer", "Search Engineer",
    "Machine Learning Engineer", "Applied ML Engineer", "AI Engineer",
    "Senior Data Scientist",
}
TITLE_TIER_B = {
    "ML Engineer", "AI Research Engineer", "Data Scientist",
    "Senior Software Engineer (ML)", "Computer Vision Engineer",
    "Junior ML Engineer", "AI Specialist", "NLP Engineer",
}
TITLE_TIER_C = {
    "Analytics Engineer", "Data Engineer", "Data Analyst",
    "Backend Engineer", "Senior Data Engineer", "Senior Software Engineer",
    "Software Engineer", "Full Stack Developer", "Cloud Engineer",
    "Java Developer", ".NET Developer", "DevOps Engineer",
    "Mobile Developer", "Frontend Engineer", "QA Engineer",
}
TITLE_TIER_D = {
    "Business Analyst", "HR Manager", "Mechanical Engineer", "Accountant",
    "Project Manager", "Customer Support", "Operations Manager",
    "Content Writer", "Sales Executive", "Civil Engineer",
    "Graphic Designer", "Marketing Manager",
}

TITLE_TIER_SCORE = {}
TITLE_TIER_SCORE.update({t: 1.00 for t in TITLE_TIER_A})
TITLE_TIER_SCORE.update({t: 0.70 for t in TITLE_TIER_B})
TITLE_TIER_SCORE.update({t: 0.30 for t in TITLE_TIER_C})
TITLE_TIER_SCORE.update({t: 0.05 for t in TITLE_TIER_D})
DEFAULT_TITLE_SCORE = 0.15  # unseen title string

# Titles whose core discipline is vision/speech/robotics rather than
# NLP/IR. JD: "People whose primary expertise is computer vision, speech,
# or robotics without significant NLP/IR exposure... you'd be re-learning
# fundamentals here." Used as a penalty modifier, not a hard filter --
# the JD says "without significant NLP/IR exposure", so we only apply
# this when the candidate's skill list also lacks IR/NLP terms.
VISION_SPEECH_TITLES = {"Computer Vision Engineer"}

# ---------------------------------------------------------------------------
# Company tiers
# ---------------------------------------------------------------------------
# Exactly 63 distinct employer names appear across the dataset's career
# history. They cluster into four clear tiers by frequency and real-world
# identity. JD: "...has shipped at least one end-to-end ranking, search,
# or recommendation system to real users at meaningful scale" and
# explicitly wants *product* companies, not consulting/services shops.
COMPANY_TIER_FAANG = {
    "Google", "Netflix", "Amazon", "Salesforce", "Uber", "Meta", "Adobe",
    "Microsoft", "Apple", "LinkedIn",
}
COMPANY_TIER_AI_NATIVE = {
    "Genpact AI", "Glance", "Rephrase.ai", "Aganitha", "Niramai",
    "Saarthi.ai", "Sarvam AI", "Mad Street Den", "Observe.AI", "Krutrim",
    "Wysa", "Haptik", "Verloop.io", "Yellow.ai", "Locobuzz",
}
COMPANY_TIER_PRODUCT = {
    "Swiggy", "Razorpay", "CRED", "Zomato", "Flipkart", "Meesho", "Nykaa",
    "InMobi", "BYJU'S", "PolicyBazaar", "Ola", "Zoho", "Vedantu", "Paytm",
    "Unacademy", "PharmEasy", "upGrad", "Freshworks", "PhonePe", "Dream11",
}
COMPANY_TIER_SERVICES = {
    "Infosys", "Wipro", "TCS", "Capgemini", "HCL", "Accenture", "Cognizant",
    "Tech Mahindra", "Mphasis",
}
# Fictional filler employers used purely as random padding in the
# generator (Office/Silicon Valley/Marvel references). Treated the same
# as services-tier: present but contribute no positive signal.
COMPANY_TIER_FILLER = {
    "Pied Piper", "Initech", "Wayne Enterprises", "Acme Corp",
    "Stark Industries", "Hooli", "Globex Inc", "Dunder Mifflin",
}

COMPANY_TIER_SCORE = {}
COMPANY_TIER_SCORE.update({c: 1.00 for c in COMPANY_TIER_FAANG})
COMPANY_TIER_SCORE.update({c: 0.95 for c in COMPANY_TIER_AI_NATIVE})
COMPANY_TIER_SCORE.update({c: 0.75 for c in COMPANY_TIER_PRODUCT})
COMPANY_TIER_SCORE.update({c: 0.20 for c in COMPANY_TIER_SERVICES})
COMPANY_TIER_SCORE.update({c: 0.20 for c in COMPANY_TIER_FILLER})
DEFAULT_COMPANY_SCORE = 0.40  # unseen employer name, e.g. foreign SMB

# Companies the JD explicitly singles out as a soft disqualifier when they
# represent the candidate's *entire* career.
# JD: "People who have only worked at consulting firms (TCS, Infosys,
#      Wipro, Accenture, Cognizant, Capgemini, etc.) in their entire
#      career... If you're currently at one of these companies but have
#      prior product-company experience, that's fine."
CONSULTING_FIRMS = COMPANY_TIER_SERVICES

# Real-world founding years for the rare AI-native employers in the
# dataset. Used purely as an honeypot check: a career_history entry that
# claims employment at one of these companies *before* it existed in
# reality is a "subtly impossible profile" per submission_spec.md
# Section 7. Verified against public sources as of June 2026; intentionally
# conservative (only companies we could confirm a precise founding year
# for are listed -- absence from this dict means "not checked", not "ok").
COMPANY_FOUNDING_YEAR = {
    "Sarvam AI": 2023,
    "Krutrim": 2023,
    "Niramai": 2016,
    "Haptik": 2013,
    "Yellow.ai": 2016,
    "Razorpay": 2014,
    "Swiggy": 2014,
    "Zomato": 2008,
    "Flipkart": 2007,
    "CRED": 2018,
    "Meesho": 2015,
    "PhonePe": 2015,
    "Paytm": 2010,
    "Dream11": 2008,
    "Ola": 2010,
}

# ---------------------------------------------------------------------------
# Education tiers
# ---------------------------------------------------------------------------
# The dataset's own `education[].tier` field already encodes prestige
# (tier_1 = IIT/IISc/MIT/Stanford/etc, tier_4/unknown = generic filler
# colleges). We use it directly with a mild weight -- the JD treats
# pedigree as a very minor signal ("skills are teachable") so this should
# never dominate the ranking.
EDUCATION_TIER_SCORE = {
    "tier_1": 1.00,
    "tier_2": 0.70,
    "tier_3": 0.45,
    "tier_4": 0.30,
    "unknown": 0.30,
}

# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------
# JD: "Location: Pune/Noida-preferred but flexible... Candidates in
#      Hyderabad, Pune, Mumbai, Delhi NCR welcome to apply. Outside India:
#      case-by-case, but we don't sponsor work visas."
PREFERRED_CITIES = {"pune", "noida"}
WELCOME_CITIES = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "gurgaon", "gurugram",
    "new delhi",
}
# "Delhi NCR" includes Noida/Gurgaon/Ghaziabad/Faridabad in addition to
# Delhi itself.
NCR_CITIES = {"delhi", "noida", "gurgaon", "gurugram", "ghaziabad", "faridabad", "new delhi"}

# ---------------------------------------------------------------------------
# Notice period
# ---------------------------------------------------------------------------
# JD: "We'd love sub-30-day notice. We can buy out up to 30 days. 30+ day
#      notice candidates are still in scope but the bar gets higher."
NOTICE_PERIOD_IDEAL_DAYS = 30
NOTICE_PERIOD_BUYOUT_DAYS = 30

# ---------------------------------------------------------------------------
# JD disqualifier rules (hard / soft)
# ---------------------------------------------------------------------------
# JD's own explicit disqualifier language, encoded so disqualifiers.py can
# apply (and *cite*) them directly in the reasoning text:
#   "If you've spent your career in pure research environments... we will
#    not move forward."                                            -> HARD
#   "If your AI experience consists primarily of recent (<12mo) LangChain/
#    OpenAI projects, unless pre-LLM ML production experience exists."
#                                                                    -> SOFT
#   "If you are a senior engineer who hasn't written production code in
#    the last 18 months..."                                         -> SOFT
#   "Title-chasers... switching companies every 1.5 years."        -> SOFT
#   "Framework enthusiasts... LangChain tutorials."                -> SOFT
#   "Consulting-only career (TCS/Infosys/Wipro/Accenture/Cognizant/
#    Capgemini)."                                                   -> SOFT
#   "Vision/speech/robotics-only without NLP/IR exposure."          -> SOFT
#   "5+ years entirely closed-source without external validation."  -> (not
#       checkable from this schema -- no papers/talks/OSS field exists)
JOB_TITLE = "Senior AI Engineer -- Founding Team"
COMPANY_NAME = "Redrob AI"
