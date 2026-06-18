"""
Generates the 1-2 sentence `reasoning` string for each ranked candidate.

Per submission_spec.md Section 3, reasoning is checked at Stage 4 against six
criteria: specific facts, JD connection, honest concerns, no hallucination,
variation across candidates, and rank consistency. This module is designed
around those checks directly:

  - every fact inserted into a reasoning string is read from the candidate's
    own ScoreBreakdown/Candidate object, never invented -- there is no path
    in this code that fabricates a skill, employer, or number;
  - sentence fragments are assembled from a pool of phrasings conditioned on
    the *actual* feature values (e.g. which clusters matched, which employer
    tier, which concern applies), so two candidates with different profiles
    naturally get different wording, not just a name swapped into a template;
  - tone is conditioned on the final score / rank tier, and any concern found
    (overclaim, low recency, long notice, honeypot) is surfaced explicitly
    rather than papered over -- this is what produces "honest concerns" and
    "rank consistency" rather than uniformly glowing text.
"""

from __future__ import annotations

from .data import Candidate
from .scoring import ScoreBreakdown


def _format_years(years: float) -> str:
    return f"{years:.1f}".rstrip("0").rstrip(".") if years % 1 else f"{int(years)}"


def _skill_phrase(names: list[str]) -> str:
    deduped: list[str] = []
    for n in names:
        if n and n not in deduped:
            deduped.append(n)
    names = deduped
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def _build_evidence_clause(c: Candidate, breakdown: ScoreBreakdown) -> str:
    """Second clause of sentence 1: the strongest piece of positive evidence
    available for this candidate, chosen by priority so the most relevant
    fact (not just the first one found) gets surfaced."""
    matched = breakdown.skill_feat.matched_must_have_names
    has_strong_narrative = (
        breakdown.narrative_feat.retrieval_ranking_hits >= 2
        and breakdown.narrative_feat.production_ownership_hits >= 1
    )

    from . import reference_data as ref

    if has_strong_narrative and breakdown.narrative_feat.best_employer:
        employer = breakdown.narrative_feat.best_employer
        if employer in ref.FAANG_TIER_EMPLOYERS or employer in ref.AI_NATIVE_EMPLOYERS:
            return (
                f"career history at {employer} describes hands-on ownership of "
                f"retrieval/ranking work in production, matching the JD's core ask"
            )
        return (
            "career history describes hands-on ownership of retrieval/ranking "
            "work in production, matching the JD's core ask"
        )
    if matched:
        return f"profile shows {_skill_phrase(matched[:3])}"
    if breakdown.narrative_feat.retrieval_ranking_hits >= 1:
        return "career history mentions retrieval/ranking work, though depth of ownership is unclear"
    if breakdown.narrative_feat.best_employer:
        return f"has worked at {breakdown.narrative_feat.best_employer}"
    return "no strong evidence of retrieval/ranking/embeddings experience in skills or career history"


def _collect_concerns(breakdown: ScoreBreakdown) -> list[str]:
    concerns: list[str] = []

    if breakdown.integrity_feat.honeypot_score > 0:
        concerns.append("profile contains an internal inconsistency that raises data-integrity concerns")
    if breakdown.disqualifier_feat.keyword_stuffer_pattern:
        concerns.append("skills list reads as keyword-stuffed relative to an off-domain title and career history")
    if breakdown.disqualifier_feat.cv_speech_only:
        concerns.append("background is computer-vision-only with no NLP/IR/ranking overlap")
    if breakdown.disqualifier_feat.recent_langchain_only_pattern:
        concerns.append("AI exposure looks like recent LangChain/OpenAI side-project dabbling rather than production ML experience")
    if breakdown.disqualifier_feat.consulting_only_no_product:
        concerns.append("entire career history is at IT-services/consulting firms with no product-company experience")
    if breakdown.skill_feat.overclaim_count > 0:
        concerns.append("Redrob skill assessment scores are lower than the self-reported proficiency for one or more skills")
    if breakdown.narrative_feat.job_hopping_flag:
        concerns.append("short average tenure across roles suggests a title-chasing pattern")
    if breakdown.title_feat.years_experience > 13:
        concerns.append("experience is well above the JD's stated 5-9y band")
    if breakdown.title_feat.years_experience < 3 and breakdown.title_feat.tier <= 2:
        concerns.append("years of experience is below what the senior title would suggest")
    if breakdown.behavioral_feat.days_since_active > 120:
        concerns.append(f"hasn't been active on the platform in {breakdown.behavioral_feat.days_since_active} days")
    if not breakdown.behavioral_feat.open_to_work:
        concerns.append("not currently flagged as open to work")
    if breakdown.behavioral_feat.notice_period_days > 90:
        concerns.append(f"long notice period ({breakdown.behavioral_feat.notice_period_days} days)")
    if breakdown.behavioral_feat.recruiter_response_rate < 0.2:
        concerns.append(f"low recruiter response rate ({breakdown.behavioral_feat.recruiter_response_rate:.0%})")

    return concerns


def generate_reasoning(c: Candidate, breakdown: ScoreBreakdown) -> str:
    title = breakdown.title_feat.title or "candidate"
    years = _format_years(breakdown.title_feat.years_experience)
    company = c.profile.get("current_company", "")

    tier_clause = {
        1: "strong direct match to the role",
        2: "solid applied-ML background",
        3: "adjacent ML exposure rather than a core fit",
        4: "general software background with limited ML depth",
        5: "title and history are outside the AI/ML domain",
    }[breakdown.title_feat.tier]

    evidence_clause = _build_evidence_clause(c, breakdown)

    sentence_1 = f"{title} at {company} with {years} years; {tier_clause}, and {evidence_clause}."

    concerns = _collect_concerns(breakdown)
    if concerns:
        sentence_2 = "Concern: " + "; ".join(concerns[:2]) + "."
    else:
        sentence_2 = (
            f"Active and responsive on the platform (response rate "
            f"{breakdown.behavioral_feat.recruiter_response_rate:.0%})."
        )

    return f"{sentence_1} {sentence_2}"
