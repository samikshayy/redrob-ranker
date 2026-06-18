"""
Structured representation of the job description ("Senior AI Engineer —
Founding Team" at Redrob AI), produced by reading job_description.docx and
translating its requirements into scoring-usable data.

This module is the single place where "what the JD wants" is encoded. If the
hackathon organizers release a different JD, only this file (and possibly the
skill clusters below) needs to change — the rest of the ranking pipeline is
JD-agnostic.

Design note on "deep job understanding": the JD is unusually explicit about
what it wants and does not want, including a dedicated section for hackathon
participants warning against keyword-matching. Rather than re-deriving these
requirements from the JD text at runtime (which would require an LLM call we
are not allowed to make during ranking), we encode the organizers' own stated
requirements directly. This is a deliberate design choice: it is more
faithful to the JD than a generic NLP extraction would be, and it keeps the
ranking step within the CPU-only, no-network, 5-minute budget.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Experience band
# ---------------------------------------------------------------------------
# JD states 5-9 years as a soft band ("a range, not a requirement"), with
# explicit willingness to consider candidates outside it if other signals are
# strong. We therefore treat this as a smooth scoring curve, not a hard cutoff.
EXPERIENCE_BAND_MIN = 5.0
EXPERIENCE_BAND_MAX = 9.0
EXPERIENCE_SOFT_FLOOR = 3.0   # below this, fit drops sharply
EXPERIENCE_SOFT_CEILING = 14.0  # above this, fit drops (overqualified / pure-research risk)

# ---------------------------------------------------------------------------
# Skill clusters
# ---------------------------------------------------------------------------
# "Things you absolutely need" from the JD, mapped onto skill vocabulary
# actually observed in candidates.jsonl. Each cluster is satisfied by ANY
# member, mirroring the JD's own framing ("we don't care which model/tech —
# we care about the operational experience").

MUST_HAVE_CLUSTERS = {
    "embeddings_retrieval": {
        "weight": 1.0,
        "skills": {
            "Embeddings", "Sentence Transformers", "Hugging Face Transformers",
            "Semantic Search", "Vector Search", "Information Retrieval",
            "Information Retrieval Systems", "RAG", "FAISS", "Recommendation Systems",
        },
    },
    "vector_db_hybrid_search": {
        "weight": 1.0,
        "skills": {
            "Pinecone", "FAISS", "Milvus", "Weaviate", "Qdrant", "pgvector",
            "Elasticsearch", "OpenSearch", "BM25", "Haystack", "LlamaIndex",
        },
    },
    "python": {
        "weight": 0.7,
        "skills": {"Python"},
    },
    "eval_for_ranking": {
        "weight": 0.9,
        "skills": {"Learning to Rank", "Feature Engineering", "Statistical Modeling"},
        # Note: NDCG/MRR/MAP/A-B-testing literacy is also assessed from
        # free-text career_history descriptions (see features.py), since
        # those terms appear in prose, not in the skills list vocabulary.
    },
}

# "Things we'd like you to have but won't reject you for" — nice-to-have,
# smaller weight, used as a tie-breaking bonus rather than a gate.
NICE_TO_HAVE_CLUSTERS = {
    "fine_tuning": {
        "weight": 0.5,
        "skills": {"LoRA", "QLoRA", "PEFT", "Fine-tuning LLMs"},
    },
    "learning_to_rank_models": {
        "weight": 0.4,
        "skills": {"Learning to Rank", "XGBoost", "Reinforcement Learning"},
    },
    "distributed_systems": {
        "weight": 0.3,
        "skills": {"Kubernetes", "Kubeflow", "MLOps", "BentoML", "Docker", "Kafka"},
    },
    "llm_core": {
        "weight": 0.4,
        "skills": {"LLMs", "Prompt Engineering", "LangChain"},
    },
}

# Core ML/AI foundations. Rare in the dataset (~1,300-1,400 occurrences out of
# 100K, same order of magnitude as cutting-edge terms like QLoRA) — their
# presence is a meaningfully positive signal, not assumed background noise.
CORE_ML_FOUNDATION_SKILLS = {
    "Python", "PyTorch", "TensorFlow", "NLP", "Machine Learning",
    "Deep Learning", "scikit-learn",
}

ALL_AI_ADJACENT_SKILLS = (
    set().union(*(c["skills"] for c in MUST_HAVE_CLUSTERS.values()))
    | set().union(*(c["skills"] for c in NICE_TO_HAVE_CLUSTERS.values()))
    | CORE_ML_FOUNDATION_SKILLS
    | {
        "LLMs", "Computer Vision", "Speech Recognition", "ASR", "TTS",
        "Image Classification", "Object Detection", "CNN", "GANs",
        "Diffusion Models", "Time Series", "Forecasting", "Data Science",
        "MLflow", "Weights & Biases", "OpenCV", "YOLO",
    }
)

# ---------------------------------------------------------------------------
# Career-narrative signal phrases
# ---------------------------------------------------------------------------
# Phrases that, when found in career_history descriptions, indicate genuine
# hands-on ownership of retrieval/ranking/eval systems -- the substance the
# JD cares about, independent of which exact skills are listed. Built from
# manual review of the dataset's recurring career_history language.
PRODUCTION_OWNERSHIP_PHRASES = [
    "shipped", "deployed", "production", "owned the", "rebuilt",
    "migrated", "designed the", "led the team", "led the migration",
    "built our", "built the", "scaled", "in production",
]

RETRIEVAL_RANKING_PHRASES = [
    "retrieval", "ranking", "embedding", "vector", "recommendation",
    "search infrastructure", "search backend", "hybrid retrieval",
    "learning-to-rank", "learning to rank", "re-ranking", "reranking",
    "candidate-jd matching", "discovery feed", "relevance",
]

EVAL_RIGOR_PHRASES = [
    "ndcg", "mrr", "map", "a/b test", "ab test", "offline-online",
    "offline/online", "eval framework", "evaluation harness",
    "click-through", "p95", "qps",
]

PRODUCTION_DEPLOYMENT_PHRASES = [
    "production", "deployed", "p95", "latency", "qps", "live", "real users",
    "scale", "scaled", "serving",
]

# Phrases that indicate the opposite: research-only or toy-project framing.
RESEARCH_ONLY_PHRASES = [
    "research lab", "academic lab", "purely academic", "no production",
    "never deployed", "research-only", "thesis project",
]

# Disqualifier-relevant title substrings (case-insensitive).
CV_SPEECH_ROBOTICS_TITLES = {
    "computer vision engineer",
}
HR_BIZ_TITLES_NOT_AI = {
    "business analyst", "hr manager", "mechanical engineer", "accountant",
    "project manager", "customer support", "operations manager",
    "content writer", "sales executive", "civil engineer",
    "graphic designer", "marketing manager",
}

# Title tiers, closest match first. Used for the title/seniority component.
# Tier 1: exact bullseye for "own the intelligence layer" (ranking/retrieval/
#         search/recommendation, ideally senior).
TITLE_TIER_1 = {
    "Senior AI Engineer", "Senior NLP Engineer", "Senior Machine Learning Engineer",
    "Staff Machine Learning Engineer", "Senior Applied Scientist", "Lead AI Engineer",
    "Recommendation Systems Engineer", "Search Engineer",
}
# Tier 2: strong applied-ML titles, not necessarily senior or retrieval-specific.
TITLE_TIER_2 = {
    "Machine Learning Engineer", "Applied ML Engineer", "AI Engineer",
    "Senior Data Scientist", "ML Engineer", "AI Research Engineer",
    "Data Scientist", "Senior Software Engineer (ML)", "NLP Engineer",
}
# Tier 3: adjacent / junior / unproven ML exposure.
TITLE_TIER_3 = {
    "Computer Vision Engineer", "Junior ML Engineer", "AI Specialist",
    "Data Engineer", "Senior Data Engineer", "Analytics Engineer",
}
# Tier 4: general software engineering, plausible transition candidates.
TITLE_TIER_4 = {
    "Software Engineer", "Senior Software Engineer", "Backend Engineer",
    "Full Stack Developer", "Data Analyst",
}
# Everything else (off-domain titles like HR Manager, Accountant, etc.) is
# implicitly Tier 5 ("the floor") and handled by the absence of a match.

# JD location preference: Tier-1 Indian cities favored, but not a hard filter.
PREFERRED_INDIA_LOCATIONS = {
    "pune", "noida", "bangalore", "bengaluru", "hyderabad", "mumbai", "delhi",
    "gurgaon", "gurugram", "delhi ncr", "chennai",
}
