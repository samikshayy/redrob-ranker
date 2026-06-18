"""
Free-text representations used for BM25 matching.

Structured features (jd_requirements + features.py) capture most of the
signal, but free text still carries information the structured schema
doesn't: the *way* a candidate describes their work ("I led the team that
migrated our keyword-search-based product to embedding-based retrieval")
correlates with genuine hands-on depth in a way a flat skill list can't.
BM25 over career-history descriptions, headline, and summary gives a
fast, dependency-free way to pick that up and catches candidates whose
narrative matches the JD's actual concerns even when their title/company
tier alone wouldn't fully capture it.
"""

from __future__ import annotations

from typing import Any, Dict

# The JD's own language, condensed into a query. Lifted close to verbatim
# from job_description.md so the BM25 query genuinely reflects what the
# role is about, not a hand-tuned keyword list designed to win on this
# specific dataset.
JD_QUERY_TEXT = """
Senior AI engineer founding team. Own the intelligence layer: ranking,
retrieval, and matching systems. Production experience with embeddings
based retrieval systems, sentence transformers, BGE, E5, deployed to real
users. Vector databases hybrid search infrastructure Pinecone Weaviate
Qdrant Milvus OpenSearch Elasticsearch FAISS. Strong Python code quality.
Evaluation frameworks for ranking systems NDCG MRR MAP offline to online
correlation A B testing. Hybrid retrieval dense sparse BM25. Learning to
rank. LLM fine tuning LoRA QLoRA PEFT. Recommendation systems search
discovery. Shipped end to end ranking search recommendation system to
real users at meaningful scale. Information retrieval before it was
fashionable.
"""


def build_candidate_document(candidate: Dict[str, Any]) -> str:
    """Concatenate the free-text fields most likely to carry genuine
    hands-on signal: headline, summary, and every career_history
    description, each tagged with its title/company so term proximity
    in the BM25 bag-of-words still loosely reflects "what this person
    actually did", not just "words that appear somewhere in their
    profile"."""
    profile = candidate["profile"]
    parts = [profile.get("headline", ""), profile.get("summary", "")]
    for job in candidate.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    return " \n".join(p for p in parts if p)
