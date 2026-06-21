"""
Combines per-candidate features (features.py) into a single explainable
score in roughly [0, 1].

Scoring philosophy
-------------------
The JD is unusually explicit that this is not a keyword-matching problem: it
wants reasoning about "the gap between what the JD says and what the JD
means", weighted by behavioral availability, and it has deliberately seeded
the dataset with traps designed to fool naive keyword matchers (honeypots,
keyword-stuffers, behavioral twins, plain-language tier-5s described as
having no buzzwords but real shipped systems).

The scoring function is therefore structured as:

    base_fit  = weighted combination of title/seniority, trust-adjusted
                skill coverage, and career-narrative substance (production
                ownership, retrieval/ranking depth, eval rigor, employer
                tier)
    base_fit *= location_fit                       (soft multiplier)
    base_fit *= behavioral_availability_multiplier  (per JD instruction)
    base_fit  = apply disqualifier penalties        (soft, not hard zeroing)
    base_fit  = apply honeypot penalty               (can dominate the score
                                                       for clearly impossible
                                                       profiles)

All weights live in this one function so they can be tuned/audited in one
place, and every component that contributes to the final number is retained
on the returned ScoreBreakdown for the reasoning generator to draw on.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Candidate
from .features import (
    BehavioralFeatures,
    DisqualifierFeatures,
    IntegrityFeatures,
    NarrativeFeatures,
    SkillFeatures,
    TitleFeatures,
    extract_behavioral_features,
    extract_disqualifier_features,
    extract_integrity_features,
    extract_narrative_features,
    extract_skill_features,
    extract_title_features,
    location_fit,
)

# Weights for the base-fit linear combination. Title tier captures "does this
# look like the right kind of role at all"; skills capture "trust-adjusted
# keyword evidence"; narrative captures "is there real substance behind it" --
# deliberately the largest single weight, since the JD repeatedly stresses
# that narrative substance (shipped systems, production ownership, employer
# tier) matters more than the skills list.
W_TITLE = 0.22
W_SKILLS = 0.28
W_NARRATIVE = 0.34
W_EXPERIENCE_FIT = 0.16

TITLE_TIER_SCORE = {1: 1.0, 2: 0.78, 3: 0.5, 4: 0.32, 5: 0.08}


@dataclass(slots=True)
class ScoreBreakdown:
    candidate_id: str
    final_score: float
    base_fit: float
    title_feat: TitleFeatures
    skill_feat: SkillFeatures
    narrative_feat: NarrativeFeatures
    disqualifier_feat: DisqualifierFeatures
    integrity_feat: IntegrityFeatures
    behavioral_feat: BehavioralFeatures
    location_score: float
    disqualifier_penalty: float
    honeypot_penalty: float


def score_candidate(c: Candidate) -> ScoreBreakdown:
    title_feat = extract_title_features(c)
    skill_feat = extract_skill_features(c)
    narrative_feat = extract_narrative_features(c)
    disqualifier_feat = extract_disqualifier_features(c, skill_feat, narrative_feat)
    integrity_feat = extract_integrity_features(c)
    behavioral_feat = extract_behavioral_features(c)
    loc_score = location_fit(c)

    title_component = TITLE_TIER_SCORE[title_feat.tier]
    # Senior-title bonus folded into title_component, small nudge only.
    if title_feat.is_senior_title and title_feat.tier <= 2:
        title_component = min(1.0, title_component + 0.05)

    skill_component = (
        0.75 * skill_feat.must_have_coverage + 0.25 * skill_feat.nice_to_have_coverage
    )
    # Core-foundation bonus: presence of Python/PyTorch/NLP/ML/DL/sklearn is a
    # meaningfully rare, positive signal in this dataset (see reference_data
    # docstring) -- small additive bonus, capped.
    skill_component = min(1.0, skill_component + 0.04 * skill_feat.core_foundation_hits)
    # Overclaim penalty: each contradicted skill claim chips away trust.
    skill_component = max(0.0, skill_component - 0.06 * skill_feat.overclaim_count)

    narrative_component = (
        0.40 * narrative_feat.employer_tier_score
        + 0.25 * min(1.0, narrative_feat.retrieval_ranking_hits / 4)
        + 0.20 * min(1.0, narrative_feat.production_ownership_hits / 4)
        + 0.15 * min(1.0, narrative_feat.eval_rigor_hits / 3)
    )
    if narrative_feat.job_hopping_flag:
        narrative_component *= 0.85  # title-chaser pattern, soft penalty

    base_fit = (
        W_TITLE * title_component
        + W_SKILLS * skill_component
        + W_NARRATIVE * narrative_component
        + W_EXPERIENCE_FIT * title_feat.experience_fit
    )

    # Location is a soft multiplier (JD: "case-by-case" outside India), not a
    # gate -- blended toward 1.0 so it nudges rather than dominates.
    base_fit *= (0.7 + 0.3 * loc_score)

    # Behavioral availability: explicit JD instruction to down-weight
    # unavailable candidates as a multiplier on top of skill-match scoring.
    base_fit *= behavioral_feat.availability_multiplier

    # Disqualifier penalties (soft, stacking, JD-stated "do NOT want" list).
    disqualifier_penalty = 0.0
    if disqualifier_feat.keyword_stuffer_pattern:
        disqualifier_penalty += 0.45
    if disqualifier_feat.cv_speech_only:
        disqualifier_penalty += 0.25
    if disqualifier_feat.recent_langchain_only_pattern:
        disqualifier_penalty += 0.35
    if disqualifier_feat.consulting_only_no_product:
        disqualifier_penalty += 0.20
    base_fit *= max(0.05, 1.0 - disqualifier_penalty)

    # Honeypot / integrity penalty: subtractive and dominant. These flags are
    # genuine impossibilities (employment predating a company's founding, a
    # years-of-experience figure that contradicts the candidate's own summary,
    # etc.), and the spec forces such profiles to relevance tier 0 in the
    # ground truth. A single hard flag should therefore be near-fatal on its
    # own -- ranking even one honeypot in the top 10 is a strong negative
    # signal, and >10% in the top 100 is a Stage-3 disqualifier. We map the
    # first flag to a 0.92 penalty and saturate quickly toward 0.985 as more
    # flags accumulate, so any flagged profile lands far below every clean one.
    if integrity_feat.honeypot_score <= 0:
        honeypot_penalty = 0.0
    else:
        honeypot_penalty = min(0.985, 0.92 + 0.04 * (integrity_feat.honeypot_score - 1.0))
    final_score = max(0.001, base_fit * (1.0 - honeypot_penalty))

    return ScoreBreakdown(
        candidate_id=c.candidate_id,
        final_score=final_score,
        base_fit=base_fit,
        title_feat=title_feat,
        skill_feat=skill_feat,
        narrative_feat=narrative_feat,
        disqualifier_feat=disqualifier_feat,
        integrity_feat=integrity_feat,
        behavioral_feat=behavioral_feat,
        location_score=loc_score,
        disqualifier_penalty=disqualifier_penalty,
        honeypot_penalty=honeypot_penalty,
    )
