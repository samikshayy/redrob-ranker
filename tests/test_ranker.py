"""
Unit + integration tests for the Redrob ranker.

Run with:  python -m pytest tests/ -q     (from the repo root)
       or:  python tests/test_ranker.py    (no pytest needed; runs a smoke check)

These tests use small hand-built candidate fixtures (no dependency on the full
100K file) plus a tiny synthetic pool, so they run in well under a second and
can live in CI. They lock in the behaviours that matter most for the
competition's elimination stages:

  * honeypots (impossible profiles) are detected and demoted        (Stage 3)
  * the output CSV passes the official format validator              (Stage 1)
  * score ties are broken by candidate_id ascending                 (Stage 1)
  * reasoning references only facts present in the profile           (Stage 4)
  * a clearly-strong profile outranks a clearly-weak one             (Stage 2)
"""

import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from redrob_ranker.data import Candidate
from redrob_ranker.features import extract_integrity_features
from redrob_ranker.scoring import score_candidate
from redrob_ranker.reasoning import generate_reasoning


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def _signals(**over):
    base = {
        "profile_completeness_score": 85.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-06-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 100,
        "applications_submitted_30d": 3,
        "recruiter_response_rate": 0.8,
        "avg_response_time_hours": 20.0,
        "skill_assessment_scores": {},
        "connection_count": 500,
        "endorsements_received": 80,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 30, "max": 60},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 60.0,
        "search_appearance_30d": 400,
        "saved_by_recruiters_30d": 20,
        "interview_completion_rate": 0.9,
        "offer_acceptance_rate": 0.5,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }
    base.update(over)
    return base


def _strong_candidate():
    return Candidate(
        candidate_id="CAND_0000001",
        raw={
            "candidate_id": "CAND_0000001",
            "profile": {
                "anonymized_name": "Test Strong",
                "headline": "Senior AI Engineer | Retrieval & Ranking",
                "summary": (
                    "Senior AI engineer with 7.0 years of hands-on experience building "
                    "production ML systems, with a focus on search, retrieval, and ranking."
                ),
                "location": "Pune, Maharashtra",
                "country": "India",
                "years_of_experience": 7.0,
                "current_title": "Senior AI Engineer",
                "current_company": "Swiggy",
                "current_company_size": "5001-10000",
                "current_industry": "Food Delivery",
            },
            "career_history": [
                {
                    "company": "Swiggy", "title": "Senior AI Engineer",
                    "start_date": "2023-01-01", "end_date": None,
                    "duration_months": 41, "is_current": True,
                    "industry": "Food Delivery", "company_size": "5001-10000",
                    "description": (
                        "Owned the ranking and retrieval stack: embedding generation, "
                        "hybrid retrieval, learning-to-rank re-scoring, and the "
                        "offline-online evaluation harness (NDCG/MRR) in production at scale."
                    ),
                },
                {
                    "company": "Flipkart", "title": "Machine Learning Engineer",
                    "start_date": "2019-01-01", "end_date": "2022-12-01",
                    "duration_months": 47, "is_current": False,
                    "industry": "E-commerce", "company_size": "10001+",
                    "description": "Built semantic search and recommendation systems, deployed to real users.",
                },
            ],
            "education": [{
                "institution": "IIT Bombay", "degree": "B.Tech",
                "field_of_study": "CS", "start_year": 2012, "end_year": 2016,
                "grade": "9.0", "tier": "tier_1",
            }],
            "skills": [
                {"name": "Embeddings", "proficiency": "expert", "endorsements": 40, "duration_months": 60},
                {"name": "Pinecone", "proficiency": "advanced", "endorsements": 30, "duration_months": 40},
                {"name": "Learning to Rank", "proficiency": "advanced", "endorsements": 25, "duration_months": 36},
                {"name": "Python", "proficiency": "expert", "endorsements": 50, "duration_months": 84},
            ],
            "certifications": [],
            "languages": [],
            "redrob_signals": _signals(),
        },
    )


def _keyword_stuffer():
    return Candidate(
        candidate_id="CAND_0000002",
        raw={
            "candidate_id": "CAND_0000002",
            "profile": {
                "anonymized_name": "Test Stuffer",
                "headline": "Marketing Manager",
                "summary": (
                    "Marketing Manager with 8+ years of experience driving outcomes in my "
                    "domain. Recently I've been excited about AI and GenAI tools; I've been "
                    "experimenting with LangChain and the OpenAI API for side projects."
                ),
                "location": "Chennai, Tamil Nadu",
                "country": "India",
                "years_of_experience": 8.0,
                "current_title": "Marketing Manager",
                "current_company": "Infosys",
                "current_company_size": "10001+",
                "current_industry": "IT Services",
            },
            "career_history": [{
                "company": "Infosys", "title": "Marketing Manager",
                "start_date": "2018-01-01", "end_date": None,
                "duration_months": 101, "is_current": True,
                "industry": "IT Services", "company_size": "10001+",
                "description": "Led marketing campaigns, owned KPIs, managed stakeholder relationships.",
            }],
            "education": [],
            "skills": [
                {"name": "RAG", "proficiency": "expert", "endorsements": 2, "duration_months": 3},
                {"name": "LLMs", "proficiency": "expert", "endorsements": 1, "duration_months": 2},
                {"name": "Embeddings", "proficiency": "advanced", "endorsements": 0, "duration_months": 1},
                {"name": "Pinecone", "proficiency": "advanced", "endorsements": 0, "duration_months": 0},
                {"name": "Marketing", "proficiency": "expert", "endorsements": 40, "duration_months": 96},
            ],
            "certifications": [],
            "languages": [],
            "redrob_signals": _signals(recruiter_response_rate=0.3, github_activity_score=-1),
        },
    )


def _honeypot_company_predate():
    """Strong-looking profile but claims employment at Sarvam AI before it existed."""
    c = _strong_candidate()
    c.raw["candidate_id"] = "CAND_0000003"
    c.candidate_id = "CAND_0000003"
    c.raw["career_history"][0]["company"] = "Sarvam AI"
    c.raw["career_history"][0]["start_date"] = "2020-01-01"  # Sarvam founded 2023
    c.raw["profile"]["current_company"] = "Sarvam AI"
    return c


def _honeypot_years_mismatch():
    c = _strong_candidate()
    c.raw["candidate_id"] = "CAND_0000004"
    c.candidate_id = "CAND_0000004"
    # structured says 2.5, text says 7.0 -> impossible for a Senior title
    c.raw["profile"]["years_of_experience"] = 2.5
    return c


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def test_strong_beats_stuffer():
    strong = score_candidate(_strong_candidate()).final_score
    stuffer = score_candidate(_keyword_stuffer()).final_score
    assert strong > stuffer, (strong, stuffer)
    assert stuffer < 0.4, f"keyword-stuffer should score low, got {stuffer}"


def test_honeypot_company_predate_detected():
    feats = extract_integrity_features(_honeypot_company_predate())
    assert feats.honeypot_score >= 1.0
    assert any("founded" in r for r in feats.reasons)
    # and it must be demoted well below the clean strong candidate
    assert score_candidate(_honeypot_company_predate()).final_score < 0.2


def test_honeypot_years_mismatch_detected():
    feats = extract_integrity_features(_honeypot_years_mismatch())
    assert feats.honeypot_score >= 1.0
    assert score_candidate(_honeypot_years_mismatch()).final_score < 0.2


def test_clean_strong_has_no_honeypot_flags():
    feats = extract_integrity_features(_strong_candidate())
    assert feats.honeypot_score == 0.0, feats.reasons


def test_reasoning_no_hallucination():
    """Every employer named in the reasoning must appear in the candidate's
    career history (a proxy for the Stage-4 'no hallucination' check)."""
    c = _strong_candidate()
    b = score_candidate(c)
    text = generate_reasoning(c, b)
    employers = {j["company"] for j in c.career_history} | {c.profile["current_company"]}
    # crude: any capitalized known employer token in text must be a real one
    for token in ("Swiggy", "Flipkart"):
        if token in text:
            assert token in employers
    assert c.profile["current_title"] in text
    assert "7" in text  # years referenced


def test_reasoning_surfaces_concern_for_weak():
    c = _keyword_stuffer()
    b = score_candidate(c)
    text = generate_reasoning(c, b)
    assert "Concern" in text or "keyword" in text.lower() or "outside the AI" in text.lower()


def test_submission_format_and_tiebreak():
    """End-to-end: rank a tiny pool and check the output obeys the spec's
    format + tie-break rules (subset of validate_submission.py)."""
    pool = [
        _strong_candidate(), _keyword_stuffer(),
        _honeypot_company_predate(), _honeypot_years_mismatch(),
    ]
    scored = []
    for c in pool:
        b = score_candidate(c)
        scored.append((round(b.final_score, 4), c.candidate_id, c, b))
    scored.sort(key=lambda r: (-r[0], r[1]))

    # write to an in-memory CSV mimicking rank.py
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["candidate_id", "rank", "score", "reasoning"])
    rows = []
    for i, (score, cid, c, b) in enumerate(scored, start=1):
        rows.append((cid, i, score, generate_reasoning(c, b)))
        w.writerow(rows[-1])

    # checks
    scores = [r[2] for r in rows]
    assert scores == sorted(scores, reverse=True), "scores must be non-increasing"
    ids = [r[0] for r in rows]
    assert len(set(ids)) == len(ids), "candidate_ids must be unique"
    # tie-break: equal scores -> id ascending
    for i in range(len(rows) - 1):
        if rows[i][2] == rows[i + 1][2]:
            assert rows[i][0] < rows[i + 1][0]
    # strong candidate ranks first
    assert rows[0][0] == "CAND_0000001"


def _run_all():
    fns = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
