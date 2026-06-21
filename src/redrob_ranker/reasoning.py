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


def _positive_highlights(c: Candidate, breakdown: ScoreBreakdown) -> list[str]:
    """Build a pool of concrete, candidate-specific positive facts to use as the
    second sentence when there are no material concerns. Each is drawn straight
    from the candidate's data so two strong candidates get different closers
    (Stage-4 'variation' check) rather than one templated line."""
    sig = c.signals
    bf = breakdown.behavioral_feat
    highlights: list[str] = []

    rr = bf.recruiter_response_rate
    saved = int(sig.get("saved_by_recruiters_30d", 0) or 0)
    views = int(sig.get("profile_views_received_30d", 0) or 0)
    gh = sig.get("github_activity_score", -1)
    notice = bf.notice_period_days
    days = bf.days_since_active
    relocate = bool(sig.get("willing_to_relocate", False))
    work_mode = sig.get("preferred_work_mode", "")
    completeness = sig.get("profile_completeness_score", 0) or 0
    endorsements = int(sig.get("endorsements_received", 0) or 0)
    edu_tiers = {e.get("tier") for e in c.education}

    # Strong recruiter demand
    if saved >= 20:
        highlights.append(f"in active recruiter demand ({saved} saves in the last 30 days)")
    elif views >= 150:
        highlights.append(f"high recruiter visibility ({views} profile views in 30 days)")
    # Engaged / responsive
    if rr >= 0.7:
        highlights.append(f"highly responsive to recruiters ({rr:.0%} response rate)")
    elif rr >= 0.4:
        highlights.append(f"reasonably responsive to recruiters ({rr:.0%} response rate)")
    # GitHub
    if isinstance(gh, (int, float)) and gh >= 50:
        highlights.append(f"strong open-source/GitHub activity (score {gh:.0f}/100)")
    # Notice period (JD prefers sub-30-day, buys out up to 30)
    if notice <= 30:
        highlights.append(f"short {notice}-day notice period, within the JD's buy-out window")
    elif notice <= 60:
        highlights.append(f"{notice}-day notice period")
    # Recency
    if days <= 30:
        highlights.append(f"active on the platform within the last {max(days,1)} days")
    # Logistics fit
    if relocate:
        highlights.append("open to relocation")
    if work_mode in ("hybrid", "flexible"):
        highlights.append(f"prefers {work_mode} work, matching the JD's hybrid cadence")
    # Education
    if "tier_1" in edu_tiers:
        highlights.append("tier-1 educational background")
    # Profile quality
    if completeness >= 85:
        highlights.append(f"near-complete profile ({completeness:.0f}% completeness)")
    if endorsements >= 100:
        highlights.append(f"heavily endorsed ({endorsements} skill endorsements)")
    # Verified nice-to-have skills matched
    nice = breakdown.skill_feat.matched_nice_to_have_names
    if nice:
        highlights.append(f"also brings {_skill_phrase(nice[:2])}")

    return highlights


def _positive_closer(c: Candidate, breakdown: ScoreBreakdown) -> str:
    """Pick 1-2 distinguishing positive facts, choosing deterministically by a
    per-candidate offset so the *selection* (not just the numbers) varies across
    candidates and the same candidate is stable across runs."""
    highlights = _positive_highlights(c, breakdown)
    if not highlights:
        return "Profile is internally consistent with the senior title and shows no availability red flags."
    seed = sum(ord(ch) for ch in c.candidate_id)
    start = seed % len(highlights)
    ordered = highlights[start:] + highlights[:start]
    chosen = ordered[:2] if len(ordered) >= 2 else ordered
    text = "; ".join(chosen)
    return text[0].upper() + text[1:] + "."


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
        sentence_2 = _positive_closer(c, breakdown)

    return f"{sentence_1} {sentence_2}"
