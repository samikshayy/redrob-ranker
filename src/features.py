"""
Structured feature engineering.

Each function here computes one named, independently-interpretable score
component in [0, 1] (occasionally slightly outside while raw, before
clipping) from a single candidate record plus the JD knowledge base in
jd_requirements.py. Keeping these as separate named functions -- rather
than one big opaque scoring blob -- is what lets reasoning.py later say
*why* a candidate ranked where they did, in terms a human reviewer can
check against the raw profile (this is exactly what Stage 4 manual review
checks for: "does the reasoning reference specific facts").
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Tuple

from . import jd_requirements as jd

TODAY = date(2026, 6, 18)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_date(s):
    if not s:
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------------
# Title fit
# ---------------------------------------------------------------------------

def score_title_fit(candidate: Dict[str, Any]) -> float:
    title = candidate["profile"]["current_title"]
    return jd.TITLE_TIER_SCORE.get(title, jd.DEFAULT_TITLE_SCORE)


# ---------------------------------------------------------------------------
# Skill fit
# ---------------------------------------------------------------------------

def _skill_trust_multiplier(skill: Dict[str, Any], assessment_scores: Dict[str, float]) -> float:
    """Down-weight a claimed skill when corroborating evidence is weak.

    Three independent trust signals, each capable of pulling the
    multiplier down on its own:
      1. Redrob's own skill assessment, when present, disagreeing with
         the claimed proficiency (claimed expert/advanced but scored
         below 40/100 on the platform's own test).
      2. Zero `duration_months` on a skill claimed at advanced/expert
         proficiency -- claiming mastery of something used for zero
         months is exactly the keyword-stuffing pattern the JD warns
         about.
      3. Zero endorsements on an advanced/expert claim with negligible
         duration -- not fatal alone (endorsements are noisy), but it
         nudges the multiplier down slightly in combination with the
         above.
    """
    name = skill["name"]
    proficiency = skill.get("proficiency", "beginner")
    duration = skill.get("duration_months", 0) or 0
    endorsements = skill.get("endorsements", 0) or 0

    multiplier = 1.0

    if proficiency in ("advanced", "expert"):
        if duration == 0:
            multiplier *= 0.35
        assessed = assessment_scores.get(name)
        if assessed is not None and assessed < 40:
            multiplier *= 0.4
        if endorsements == 0 and duration < 6:
            multiplier *= 0.8

    return multiplier


def score_skill_fit(candidate: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    """Weighted, trust-adjusted skill match against the JD vocabulary.

    Returns (score in [0,1], matched_core_skills, matched_adjacent_skills)
    so reasoning.py can cite the actual skill names that drove the score.
    """
    skills = candidate.get("skills", [])
    assessment_scores = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}

    if not skills:
        return 0.0, [], []

    weighted_sum = 0.0
    matched_core = []
    matched_adjacent = []

    for skill in skills:
        name = skill["name"]
        base_weight = jd.SKILL_WEIGHTS.get(name, jd.DEFAULT_SKILL_WEIGHT)
        trust = _skill_trust_multiplier(skill, assessment_scores)
        weighted_sum += base_weight * trust

        if name in jd.CORE_SKILLS and trust >= 0.5:
            matched_core.append(name)
        elif name in jd.ADJACENT_SKILLS and trust >= 0.5:
            matched_adjacent.append(name)

    # Normalize against a saturating target rather than raw skill count,
    # since candidates have different-length skill lists for reasons
    # unrelated to quality (synthetic generator places a roughly-fixed
    # number of skills regardless of role). A candidate hitting ~6 fully
    # trusted core-skill-equivalents saturates the score.
    SATURATION = 6.0
    score = clip01(weighted_sum / SATURATION)

    return score, matched_core, matched_adjacent


# ---------------------------------------------------------------------------
# Experience fit
# ---------------------------------------------------------------------------

def score_experience_fit(candidate: Dict[str, Any]) -> float:
    """Smooth curve centered on the JD's 5-9y band (ideal 6-8y).

    JD frames the band explicitly as non-strict: "we'll seriously
    consider candidates outside the band if other signals are strong."
    A hard cutoff would contradict that and would also incorrectly zero
    out the (real, present-in-data) 16+ year senior candidate. So: full
    score inside the ideal sub-band, smooth falloff outside the wider
    band, slower falloff above (overqualified) than below (underqualified,
    since the JD's hard disqualifiers bite earlier on the low side --
    pure junior profiles are filtered out mostly via title/company tier
    rather than here).
    """
    years = candidate["profile"]["years_of_experience"]

    if jd.EXPERIENCE_IDEAL_MIN <= years <= jd.EXPERIENCE_IDEAL_MAX:
        return 1.0
    if years < jd.EXPERIENCE_IDEAL_MIN:
        gap = jd.EXPERIENCE_IDEAL_MIN - years
        return clip01(1.0 - gap / jd.EXPERIENCE_IDEAL_MIN)
    gap = years - jd.EXPERIENCE_IDEAL_MAX
    return clip01(1.0 - gap / 12.0)


# ---------------------------------------------------------------------------
# Company / career-history fit
# ---------------------------------------------------------------------------

def score_company_fit(candidate: Dict[str, Any]) -> float:
    """Best company tier reached across the full career history.

    We use *best*, not *current*, because the JD cares whether the
    candidate has ever shipped at a real product company -- a candidate
    currently at a services firm with prior product-company experience
    is explicitly called out as fine.
    """
    history = candidate.get("career_history", [])
    if not history:
        return jd.DEFAULT_COMPANY_SCORE
    best = max(
        jd.COMPANY_TIER_SCORE.get(job["company"], jd.DEFAULT_COMPANY_SCORE)
        for job in history
    )
    return best


def is_consulting_only_career(candidate: Dict[str, Any]) -> bool:
    """True if every employer in the candidate's history is a consulting/
    services firm. JD explicit soft disqualifier; only fires when the
    *entire* career (not just the current job) is services-only.
    """
    history = candidate.get("career_history", [])
    if not history:
        return False
    companies = {job["company"] for job in history}
    return companies.issubset(jd.CONSULTING_FIRMS)


def is_title_chaser(candidate: Dict[str, Any]) -> bool:
    """3+ jobs, every one held <=18 months -- JD's 'switching every 1.5
    years' pattern."""
    history = candidate.get("career_history", [])
    if len(history) < 3:
        return False
    return all((job.get("duration_months") or 0) <= 18 for job in history)


def months_since_production_code(candidate: Dict[str, Any]) -> float:
    """Approximate months since the candidate's most recent role ended,
    used as a proxy for the JD's "hasn't written production code in 18
    months because they moved into architecture/tech-lead" disqualifier.

    The schema has no explicit IC-vs-manager flag, so we use the
    conservative proxy: if no career_history entry is currently active,
    measure the gap since the most recent end_date.
    """
    history = candidate.get("career_history", [])
    if not history:
        return 0.0
    current = [job for job in history if job.get("is_current")]
    if current:
        return 0.0
    most_recent_end = None
    for job in history:
        end = _parse_date(job.get("end_date"))
        if end and (most_recent_end is None or end > most_recent_end):
            most_recent_end = end
    if most_recent_end is None:
        return 0.0
    delta_days = (TODAY - most_recent_end).days
    return max(0.0, delta_days / 30.4)


# ---------------------------------------------------------------------------
# Education fit
# ---------------------------------------------------------------------------

def score_education_fit(candidate: Dict[str, Any]) -> float:
    education = candidate.get("education", [])
    if not education:
        return jd.EDUCATION_TIER_SCORE["unknown"]
    best_tier_score = max(
        jd.EDUCATION_TIER_SCORE.get(e.get("tier", "unknown"), jd.EDUCATION_TIER_SCORE["unknown"])
        for e in education
    )
    return best_tier_score


# ---------------------------------------------------------------------------
# Location fit
# ---------------------------------------------------------------------------

def score_location_fit(candidate: Dict[str, Any]) -> float:
    profile = candidate["profile"]
    country = (profile.get("country") or "").strip().lower()
    location = (profile.get("location") or "").strip().lower()
    city = location.split(",")[0].strip() if location else ""

    willing_to_relocate = candidate.get("redrob_signals", {}).get("willing_to_relocate", False)

    if country != "india":
        # JD: "Outside India: case-by-case, but we don't sponsor work
        # visas." Treated as a meaningful penalty, softened somewhat if
        # the candidate has explicitly flagged willingness to relocate.
        return 0.25 if willing_to_relocate else 0.10

    if city in jd.PREFERRED_CITIES:
        return 1.0
    if city in jd.NCR_CITIES:
        return 0.95
    if city in jd.WELCOME_CITIES:
        return 0.85
    # Any other Indian city: JD is explicitly open to relocation
    # candidates from "Tier-1 Indian cities", softened by willingness.
    return 0.65 if willing_to_relocate else 0.45


# ---------------------------------------------------------------------------
# Notice period fit
# ---------------------------------------------------------------------------

def score_notice_period_fit(candidate: Dict[str, Any]) -> float:
    days = candidate.get("redrob_signals", {}).get("notice_period_days", 90)
    if days <= jd.NOTICE_PERIOD_IDEAL_DAYS:
        return 1.0
    if days <= jd.NOTICE_PERIOD_BUYOUT_DAYS + 30:
        # Still "in scope but the bar gets higher" -- linear falloff
        # through the next 30 days beyond the ideal buyout window.
        return clip01(1.0 - (days - jd.NOTICE_PERIOD_IDEAL_DAYS) / 60.0)
    return clip01(1.0 - (days - jd.NOTICE_PERIOD_IDEAL_DAYS) / 150.0)


# ---------------------------------------------------------------------------
# Vision/speech-only penalty
# ---------------------------------------------------------------------------

def has_nlp_ir_exposure(candidate: Dict[str, Any]) -> bool:
    skill_names = {s["name"] for s in candidate.get("skills", [])}
    nlp_ir_terms = {
        "NLP", "Natural Language Processing", "Information Retrieval",
        "Information Retrieval Systems", "Semantic Search", "RAG",
        "Embeddings", "Sentence Transformers", "LLMs", "Search Infrastructure",
        "Ranking Systems", "Learning to Rank",
    }
    return bool(skill_names & nlp_ir_terms)


def is_vision_speech_only(candidate: Dict[str, Any]) -> bool:
    title = candidate["profile"]["current_title"]
    if title not in jd.VISION_SPEECH_TITLES:
        return False
    return not has_nlp_ir_exposure(candidate)


# ---------------------------------------------------------------------------
# Behavioral signal composite ("availability" multiplier)
# ---------------------------------------------------------------------------

def score_behavioral_signal(candidate: Dict[str, Any]) -> float:
    """JD: "a perfect-on-paper candidate who hasn't logged in for 6
    months and has a 5% recruiter response rate is, for hiring purposes,
    not actually available. Down-weight them appropriately."

    Combines recency of activity, recruiter responsiveness, open-to-work
    status, and interview follow-through into a single [0,1] modifier
    applied on top of the skill/experience/company score -- a
    behaviorally-dead profile should pull a great-on-paper candidate down
    a lot, while a behaviorally-great profile shouldn't single-handedly
    rescue a bad skills/experience match.
    """
    sig = candidate.get("redrob_signals", {})

    last_active = _parse_date(sig.get("last_active_date"))
    days_inactive = (TODAY - last_active).days if last_active else 365
    # Full credit up to 30 days inactive, linear falloff to 0 by 270 days.
    recency_score = clip01(1.0 - max(0, days_inactive - 30) / 240.0)

    response_rate = sig.get("recruiter_response_rate", 0.0) or 0.0

    open_to_work = 1.0 if sig.get("open_to_work_flag") else 0.4

    interview_completion = sig.get("interview_completion_rate", 0.5)
    if interview_completion is None:
        interview_completion = 0.5

    # Weighted blend; recency and response rate matter most because
    # they're the most direct read on "can we actually reach this person".
    composite = (
        0.40 * recency_score
        + 0.35 * response_rate
        + 0.15 * open_to_work
        + 0.10 * interview_completion
    )
    return clip01(composite)


# ---------------------------------------------------------------------------
# Aggregate raw-feature extraction (used by both scoring.py and
# reasoning.py so the two stay consistent)
# ---------------------------------------------------------------------------

def extract_all_features(candidate: Dict[str, Any]) -> Dict[str, Any]:
    skill_score, matched_core, matched_adjacent = score_skill_fit(candidate)
    return {
        "title_score": score_title_fit(candidate),
        "skill_score": skill_score,
        "matched_core_skills": matched_core,
        "matched_adjacent_skills": matched_adjacent,
        "experience_score": score_experience_fit(candidate),
        "company_score": score_company_fit(candidate),
        "education_score": score_education_fit(candidate),
        "location_score": score_location_fit(candidate),
        "notice_period_score": score_notice_period_fit(candidate),
        "behavioral_score": score_behavioral_signal(candidate),
        "is_consulting_only": is_consulting_only_career(candidate),
        "is_title_chaser": is_title_chaser(candidate),
        "is_vision_speech_only": is_vision_speech_only(candidate),
        "months_since_production_code": months_since_production_code(candidate),
    }
