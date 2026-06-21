"""
Feature extraction: turns a raw Candidate record into a structured set of
signals the scorer can combine. Every feature here is something a human
recruiter could point to and explain -- this is what makes the final ranking
explainable rather than a black box.

The module is organized into five feature groups, mirroring the five scoring
components described in the README:

  1. title_features      -- title/seniority match against the JD's ideal profile
  2. skill_features       -- trust-adjusted skill-cluster coverage
  3. narrative_features    -- career_history substance (production ownership,
                              retrieval/ranking depth, eval rigor, company tier)
  4. disqualifier_features -- JD-stated soft disqualifiers (consulting-only
                              career, CV/speech-only, keyword-stuffing pattern)
  5. integrity_features    -- honeypot / impossible-profile detection

and a behavioral-signal feature group built straight from redrob_signals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime

from . import jd_config as jd
from . import reference_data as ref
from .data import Candidate

TODAY = date(2026, 6, 18)


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 1. Title / seniority features
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TitleFeatures:
    tier: int                 # 1 (best) .. 5 (off-domain)
    title: str
    years_experience: float
    experience_fit: float     # 0..1, peak inside the JD's 5-9y band
    is_senior_title: bool


def extract_title_features(c: Candidate) -> TitleFeatures:
    title = c.profile.get("current_title", "")
    years = float(c.profile.get("years_of_experience", 0) or 0)

    if title in jd.TITLE_TIER_1:
        tier = 1
    elif title in jd.TITLE_TIER_2:
        tier = 2
    elif title in jd.TITLE_TIER_3:
        tier = 3
    elif title in jd.TITLE_TIER_4:
        tier = 4
    else:
        tier = 5

    experience_fit = _experience_curve(years)
    is_senior_title = any(
        kw in title.lower() for kw in ("senior", "staff", "lead", "principal")
    )

    return TitleFeatures(
        tier=tier,
        title=title,
        years_experience=years,
        experience_fit=experience_fit,
        is_senior_title=is_senior_title,
    )


def _experience_curve(years: float) -> float:
    """Smooth 0..1 fit curve, peaking across the JD's stated 5-9y band and
    falling off below a soft floor / above a soft ceiling. The JD explicitly
    says the band is "a range, not a requirement", so this is deliberately a
    gentle curve rather than a hard gate."""
    lo, hi = jd.EXPERIENCE_BAND_MIN, jd.EXPERIENCE_BAND_MAX
    floor, ceiling = jd.EXPERIENCE_SOFT_FLOOR, jd.EXPERIENCE_SOFT_CEILING

    if lo <= years <= hi:
        return 1.0
    if years < lo:
        if years <= floor:
            return max(0.0, years / floor) * 0.5
        # linear ramp from floor..lo mapped to 0.5..1.0
        return 0.5 + 0.5 * (years - floor) / (lo - floor)
    # years > hi
    if years >= ceiling:
        return 0.35  # still possible, but JD flags overqualified/research risk
    return 1.0 - 0.65 * (years - hi) / (ceiling - hi)


# ---------------------------------------------------------------------------
# 2. Skill features (trust-adjusted)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SkillFeatures:
    must_have_coverage: float       # 0..1 across must-have clusters, trust-weighted
    nice_to_have_coverage: float    # 0..1 across nice-to-have clusters
    core_foundation_hits: int       # count of CORE_ML_FOUNDATION_SKILLS present
    overclaim_count: int            # skills where assessment score contradicts proficiency
    assessed_skill_count: int       # candidate has *any* verified assessment at all
    matched_must_have_names: list[str] = field(default_factory=list)
    matched_nice_to_have_names: list[str] = field(default_factory=list)


_PROFICIENCY_WEIGHT = {"beginner": 0.4, "intermediate": 0.65, "advanced": 0.85, "expert": 1.0}


def _skill_trust_weight(skill: dict, assessment_scores: dict[str, float]) -> float:
    """Weight a single skill claim by proficiency, endorsements, duration, and
    -- crucially -- whether the platform's own skill assessment corroborates
    or contradicts the self-reported proficiency. This directly targets the
    keyword-stuffing trap: a candidate can *list* "RAG" with "expert"
    proficiency, but if Redrob's own assessment score for that skill is low,
    or there are zero endorsements and zero duration, the claim is discounted.
    """
    prof = skill.get("proficiency", "beginner")
    base = _PROFICIENCY_WEIGHT.get(prof, 0.4)

    endorsements = skill.get("endorsements", 0) or 0
    duration = skill.get("duration_months", 0) or 0

    # Endorsement/duration trust multiplier: a claimed-expert skill with 0
    # endorsements and 0 duration is far less credible than one backed by
    # months of use and peer endorsement.
    trust = 0.6 + 0.2 * min(1.0, endorsements / 20) + 0.2 * min(1.0, duration / 24)

    name = skill.get("name", "")
    if name in assessment_scores:
        assessed = assessment_scores[name] / 100.0
        # Where a verified assessment exists, blend it in heavily -- it's a
        # platform-verified signal, not a self-report.
        trust = 0.4 * trust + 0.6 * assessed

    return base * trust


def extract_skill_features(c: Candidate) -> SkillFeatures:
    assessment_scores = c.signals.get("skill_assessment_scores", {}) or {}
    skill_map = {s.get("name"): s for s in c.skills if s.get("name")}

    def cluster_coverage(clusters: dict) -> tuple[float, list[str]]:
        total_weight = sum(cl["weight"] for cl in clusters.values())
        if total_weight == 0:
            return 0.0, []
        score = 0.0
        matched = []
        for cl in clusters.values():
            best = 0.0
            best_name = None
            for skill_name in cl["skills"]:
                if skill_name in skill_map:
                    w = _skill_trust_weight(skill_map[skill_name], assessment_scores)
                    if w > best:
                        best = w
                        best_name = skill_name
            score += cl["weight"] * best
            if best_name:
                matched.append(best_name)
        return score / total_weight, matched

    must_cov, must_matched = cluster_coverage(jd.MUST_HAVE_CLUSTERS)
    nice_cov, nice_matched = cluster_coverage(jd.NICE_TO_HAVE_CLUSTERS)

    core_hits = sum(1 for s in jd.CORE_ML_FOUNDATION_SKILLS if s in skill_map)

    overclaim = 0
    for name, score in assessment_scores.items():
        sk = skill_map.get(name)
        if not sk:
            continue
        if sk.get("proficiency") in ("advanced", "expert") and score < 40:
            overclaim += 1

    return SkillFeatures(
        must_have_coverage=must_cov,
        nice_to_have_coverage=nice_cov,
        core_foundation_hits=core_hits,
        overclaim_count=overclaim,
        assessed_skill_count=len(assessment_scores),
        matched_must_have_names=must_matched,
        matched_nice_to_have_names=nice_matched,
    )


# ---------------------------------------------------------------------------
# 3. Career-narrative features
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class NarrativeFeatures:
    employer_tier_score: float       # 0..1, best employer tier seen in history
    best_employer: str | None
    production_ownership_hits: int
    retrieval_ranking_hits: int
    eval_rigor_hits: int
    num_jobs: int
    avg_tenure_months: float
    job_hopping_flag: bool           # frequent <18mo tenure across many jobs
    entire_career_consulting: bool


_EMPLOYER_TIER_SCORE = {
    "faang": 1.0,
    "ai_native": 0.9,
    "product": 0.65,
    "consulting": 0.3,
    "filler": 0.15,
}


def _employer_tier(company: str) -> str:
    if company in ref.FAANG_TIER_EMPLOYERS:
        return "faang"
    if company in ref.AI_NATIVE_EMPLOYERS:
        return "ai_native"
    if company in ref.PRODUCT_EMPLOYERS:
        return "product"
    if company in ref.CONSULTING_EMPLOYERS:
        return "consulting"
    if company in ref.FILLER_EMPLOYERS:
        return "filler"
    return "filler"  # unknown companies treated conservatively as filler-tier


def _count_phrase_hits(text: str, phrases: list[str]) -> int:
    text_l = text.lower()
    return sum(1 for p in phrases if p in text_l)


# Seniority rank of common title prefixes, used to detect upward title-chasing.
_SENIORITY_RANK = [
    ("junior", 0), ("associate", 0),
    ("", 1),  # plain IC (no seniority prefix) — default
    ("senior", 2), ("sr.", 2), ("sr ", 2),
    ("staff", 3), ("lead", 3), ("principal", 4),
]


def _seniority_level(title: str) -> int:
    t = (title or "").lower()
    level = 1
    for kw, rank in _SENIORITY_RANK:
        if kw and kw in t:
            level = max(level, rank)
    if "junior" in t or "associate" in t:
        return 0
    return level


def _has_title_escalation(history: list[dict]) -> bool:
    """True if the candidate's titles climb the seniority ladder over time
    (oldest -> newest), i.e. the title-chasing pattern. Requires a net increase
    of at least two seniority levels across the career."""
    if len(history) < 3:
        return False
    # order oldest -> newest by start_date
    ordered = sorted(
        history,
        key=lambda j: _parse_date(j.get("start_date")) or date(1900, 1, 1),
    )
    levels = [_seniority_level(j.get("title", "")) for j in ordered]
    return (levels[-1] - levels[0]) >= 2


def extract_narrative_features(c: Candidate) -> NarrativeFeatures:
    history = c.career_history
    all_text = " ".join(job.get("description", "") for job in history)

    best_tier_score = 0.0
    best_employer = None
    for job in history:
        company = job.get("company", "")
        tier = _employer_tier(company)
        score = _EMPLOYER_TIER_SCORE[tier]
        if score > best_tier_score:
            best_tier_score = score
            best_employer = company

    production_hits = _count_phrase_hits(all_text, jd.PRODUCTION_OWNERSHIP_PHRASES)
    retrieval_hits = _count_phrase_hits(all_text, jd.RETRIEVAL_RANKING_PHRASES)
    eval_hits = _count_phrase_hits(all_text, jd.EVAL_RIGOR_PHRASES)

    num_jobs = len(history)
    durations = [job.get("duration_months", 0) or 0 for job in history]
    avg_tenure = sum(durations) / num_jobs if num_jobs else 0.0

    # Job-hopping / title-chasing: the JD's specific anti-pattern is
    # "optimizing for 'Senior' -> 'Staff' -> 'Principal' titles by switching
    # companies every 1.5 years". We therefore require BOTH (a) consistently
    # short tenure across several roles AND (b) an actual upward title
    # escalation across those roles. Normal lateral mobility (e.g. Applied ML
    # -> NLP -> Search Engineer at ~15-18mo each) is not penalised, because the
    # JD only objects to title-chasing, not to changing jobs.
    job_hopping = num_jobs >= 3 and avg_tenure < 15 and _has_title_escalation(history)

    companies = {job.get("company", "") for job in history}
    entire_career_consulting = bool(companies) and companies.issubset(
        ref.CONSULTING_EMPLOYERS
    )

    return NarrativeFeatures(
        employer_tier_score=best_tier_score,
        best_employer=best_employer,
        production_ownership_hits=production_hits,
        retrieval_ranking_hits=retrieval_hits,
        eval_rigor_hits=eval_hits,
        num_jobs=num_jobs,
        avg_tenure_months=avg_tenure,
        job_hopping_flag=job_hopping,
        entire_career_consulting=entire_career_consulting,
    )


# ---------------------------------------------------------------------------
# 4. Disqualifier features (JD's explicit "do NOT want" list)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class DisqualifierFeatures:
    cv_speech_only: bool             # CV/speech/robotics title with no NLP/IR/ranking overlap
    keyword_stuffer_pattern: bool    # off-domain title + many AI skills + no AI narrative
    recent_langchain_only_pattern: bool  # JD's named trap: AI exposure = recent OpenAI/LangChain dabbling only
    consulting_only_no_product: bool


def _is_off_domain_title(title: str) -> bool:
    return title.lower() in jd.HR_BIZ_TITLES_NOT_AI


def extract_disqualifier_features(
    c: Candidate, skill_feat: SkillFeatures, narrative_feat: NarrativeFeatures
) -> DisqualifierFeatures:
    title = c.profile.get("current_title", "")
    summary = c.profile.get("summary", "").lower()

    cv_speech_only = False
    if title.lower() in jd.CV_SPEECH_ROBOTICS_TITLES:
        # Only a disqualifier if there's *no* sign of NLP/IR/ranking exposure
        # elsewhere in skills or narrative -- the JD says "without significant
        # NLP/IR exposure", implying some CV+IR combination candidates exist
        # and should not be auto-penalized.
        has_ir_overlap = narrative_feat.retrieval_ranking_hits > 0 or any(
            n in {s.get("name") for s in c.skills}
            for n in ("NLP", "Information Retrieval", "Semantic Search", "RAG")
        )
        cv_speech_only = not has_ir_overlap

    ai_skill_count = sum(
        1 for s in c.skills if s.get("name") in jd.ALL_AI_ADJACENT_SKILLS
    )
    off_domain = _is_off_domain_title(title)
    # The dataset's literal trap: an off-domain title with many AI-sounding
    # skills listed, but essentially no career-history evidence of doing AI
    # work (no retrieval/ranking/production-ownership language at all).
    keyword_stuffer = (
        off_domain
        and ai_skill_count >= 4
        and narrative_feat.retrieval_ranking_hits == 0
        and narrative_feat.production_ownership_hits == 0
    )

    # JD's named trap: "AI experience consists primarily of recent (<12mo)
    # projects using LangChain to call OpenAI" without pre-LLM production ML
    # experience. We detect this from the dataset's own recurring archetype
    # language ("experimented with the OpenAI and Anthropic APIs ... haven't
    # done it in a professional capacity", "LangChain and the OpenAI API for
    # side projects") combined with the absence of any verified ML production
    # narrative.
    recent_langchain_phrases = (
        "haven't done it in a professional capacity" in summary
        or ("langchain" in summary and "side project" in summary)
        or ("openai" in summary and "side project" in summary and "production" not in summary)
    )
    recent_langchain_only = recent_langchain_phrases and (
        narrative_feat.production_ownership_hits == 0
        and skill_feat.must_have_coverage < 0.3
    )

    consulting_only_no_product = narrative_feat.entire_career_consulting

    return DisqualifierFeatures(
        cv_speech_only=cv_speech_only,
        keyword_stuffer_pattern=keyword_stuffer,
        recent_langchain_only_pattern=recent_langchain_only,
        consulting_only_no_product=consulting_only_no_product,
    )


# ---------------------------------------------------------------------------
# 5. Integrity / honeypot features
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class IntegrityFeatures:
    honeypot_score: float            # 0 (clean) .. 1+ (multiple impossible-profile signals)
    reasons: list[str] = field(default_factory=list)


_YEARS_IN_SUMMARY_RE = re.compile(
    r"(?:with|has)\s+(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of", re.IGNORECASE
)


def _years_mentioned_in_summary(summary: str) -> float | None:
    m = _YEARS_IN_SUMMARY_RE.search(summary)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def extract_integrity_features(c: Candidate) -> IntegrityFeatures:
    reasons: list[str] = []
    score = 0.0

    profile = c.profile
    structured_years = float(profile.get("years_of_experience", 0) or 0)
    title = profile.get("current_title", "")
    history = c.career_history

    # (a) Employment predates the company's real-world founding year.
    for job in history:
        company = job.get("company", "")
        founding_year = ref.COMPANY_FOUNDING_YEAR.get(company)
        if founding_year is None:
            continue
        start = _parse_date(job.get("start_date"))
        if start and start.year < founding_year:
            score += 1.0
            reasons.append(
                f"career_history claims employment at {company} starting "
                f"{job.get('start_date')}, but {company} was founded in "
                f"{founding_year} (company didn't exist yet)"
            )

    # (b) duration_months vs (end_date - start_date) arithmetic mismatch.
    for job in history:
        start = _parse_date(job.get("start_date"))
        end = _parse_date(job.get("end_date")) or TODAY
        if start:
            actual_months = (end.year - start.year) * 12 + (end.month - start.month)
            claimed = job.get("duration_months", actual_months) or 0
            if abs(actual_months - claimed) > 6:
                score += 0.5
                reasons.append(
                    f"{job.get('company', 'a job')}: stated duration_months="
                    f"{claimed} doesn't match start/end dates (~{actual_months} months)"
                )

    # (c) years_of_experience (structured field) badly contradicts the years
    # mentioned in the free-text summary. Real profiles are internally
    # consistent; a large gap in EITHER direction is a fabrication artifact.
    #
    # Small template-driven drift (a year or two) is common dataset noise and
    # is not penalized. We flag only large, seniority-breaking contradictions:
    #   - a big gap (>= 3 years) between the two figures, OR
    #   - a gap >= 2.5 years where the structured value would make a senior
    #     title implausible (e.g. "Senior ... Engineer" with < 3 years).
    # Confirmed honeypots caught by this rule:
    #   CAND_0093547 (yoe=2.9, text="6.3 years", Senior MLE)
    #   CAND_0037000 (yoe=2.7, text="6.3 years", Search Engineer)
    #   CAND_0039754 (yoe=16.2, text="8.3 years", Senior Applied Scientist)
    summary_years = _years_mentioned_in_summary(profile.get("summary", ""))
    if summary_years is not None:
        gap = abs(summary_years - structured_years)
        is_senior_title = any(
            kw in title.lower() for kw in ("senior", "staff", "lead", "principal")
        )
        seniority_breaking = (
            gap >= 2.5
            and structured_years < jd.EXPERIENCE_SOFT_FLOOR
            and is_senior_title
        )
        large_gap = gap >= 3.0
        if seniority_breaking or large_gap:
            score += 1.0
            reasons.append(
                f"profile.years_of_experience={structured_years} is inconsistent "
                f"with the summary text, which describes {summary_years} years of "
                f"experience (gap of {gap:.1f} years)"
            )

    # (d) Multiple skills simultaneously claimed at expert/advanced
    # proficiency with zero duration_months -- the spec's literal honeypot
    # example ("'expert' proficiency in 10 skills with 0 years used").
    zero_dur_high_prof = sum(
        1
        for s in c.skills
        if s.get("duration_months", 0) == 0 and s.get("proficiency") in ("advanced", "expert")
    )
    if zero_dur_high_prof >= 3:
        score += 1.0
        reasons.append(
            f"{zero_dur_high_prof} skills claimed at advanced/expert proficiency "
            f"with 0 months of use"
        )

    return IntegrityFeatures(honeypot_score=score, reasons=reasons)


# ---------------------------------------------------------------------------
# Behavioral signal features (redrob_signals)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class BehavioralFeatures:
    availability_multiplier: float   # 0..~1.2, multiplicative modifier on base fit
    days_since_active: int
    open_to_work: bool
    recruiter_response_rate: float
    notice_period_days: int
    verified_trust_score: float      # 0..1, verification + completeness


def extract_behavioral_features(c: Candidate) -> BehavioralFeatures:
    sig = c.signals

    last_active = _parse_date(sig.get("last_active_date")) or TODAY
    days_since_active = (TODAY - last_active).days

    open_to_work = bool(sig.get("open_to_work_flag", False))
    response_rate = float(sig.get("recruiter_response_rate", 0) or 0)
    notice = int(sig.get("notice_period_days", 90) or 90)
    interview_completion = float(sig.get("interview_completion_rate", 0.5) or 0.5)

    # Recency decay: candidates inactive for a long time are "not actually
    # available" per the JD's explicit instruction, even with a perfect
    # profile. Smooth decay rather than a hard cutoff.
    if days_since_active <= 30:
        recency_factor = 1.0
    elif days_since_active <= 90:
        recency_factor = 1.0 - 0.3 * (days_since_active - 30) / 60
    elif days_since_active <= 180:
        recency_factor = 0.7 - 0.3 * (days_since_active - 90) / 90
    else:
        recency_factor = max(0.25, 0.4 - 0.15 * (days_since_active - 180) / 180)

    open_factor = 1.05 if open_to_work else 0.85
    response_factor = 0.7 + 0.4 * response_rate          # 0.7..1.1
    notice_factor = 1.05 if notice <= 30 else (1.0 if notice <= 60 else 0.92 if notice <= 90 else 0.85)
    interview_factor = 0.85 + 0.25 * interview_completion  # 0.85..1.1

    availability_multiplier = (
        recency_factor * open_factor * response_factor * notice_factor * interview_factor
    ) ** (1 / 5)  # geometric-mean-ish blend so no single factor dominates
    # Renormalize: the product of midpoints should map back near 1.0.
    availability_multiplier = max(0.35, min(1.25, availability_multiplier * 1.0))

    verified_count = sum(
        bool(sig.get(k, False)) for k in ("verified_email", "verified_phone", "linkedin_connected")
    )
    completeness = float(sig.get("profile_completeness_score", 50) or 50) / 100.0
    verified_trust_score = 0.5 * (verified_count / 3) + 0.5 * completeness

    return BehavioralFeatures(
        availability_multiplier=availability_multiplier,
        days_since_active=days_since_active,
        open_to_work=open_to_work,
        recruiter_response_rate=response_rate,
        notice_period_days=notice,
        verified_trust_score=verified_trust_score,
    )


# ---------------------------------------------------------------------------
# Location feature
# ---------------------------------------------------------------------------

def location_fit(c: Candidate) -> float:
    """0..1 bonus for matching the JD's stated location preference (Pune/
    Noida-preferred, Tier-1 Indian cities welcome, international case-by-case,
    no visa sponsorship). Soft preference, not a filter -- the JD explicitly
    welcomes Hyderabad/Pune/Mumbai/Delhi-NCR candidates and says "case-by-case"
    for outside India."""
    country = (c.profile.get("country") or "").lower()
    location = (c.profile.get("location") or "").lower()
    willing_to_relocate = bool(c.signals.get("willing_to_relocate", False))

    if country != "india":
        return 0.55 if willing_to_relocate else 0.25

    if any(city in location for city in ("pune", "noida")):
        return 1.0
    if any(city in location for city in jd.PREFERRED_INDIA_LOCATIONS):
        return 0.9
    # Other Indian cities: still in-country, still plausible.
    return 0.75 if willing_to_relocate else 0.7
