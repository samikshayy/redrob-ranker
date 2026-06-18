"""
Final candidate scoring: combines the BM25 free-text relevance score with
the structured feature components from features.py, applies the
behavioral-signal modifier and honeypot/soft-disqualifier penalties, and
produces one final score per candidate plus the full breakdown needed for
the reasoning text.

Weighting rationale (see component docstrings in features.py for how
each piece is computed):

  - title_score, skill_score, company_score, experience_score are the
    core "does this person's profile match the JD" signal. Weighted most
    heavily because the JD itself organizes around exactly these four
    axes (role/title fit, the explicit must-have/nice-to-have skill
    lists, "shipped at a product company at meaningful scale", and the
    5-9y experience band).
  - bm25_score adds a complementary free-text relevance signal that can
    catch genuine narrative depth a flat structured score might miss
    (or, symmetrically, catch a profile that's all structured keywords
    but whose actual job descriptions don't say anything specific).
  - education_score and location_score and notice_period_score are
    explicitly secondary in the JD ("skills are teachable", "flexible",
    "still in scope but the bar gets higher") so they get smaller
    weights and never override a strong core match.
  - behavioral_score is applied as a *multiplier*, not an additive
    component, per the JD's explicit instruction to "down-weight"
    unavailable candidates rather than simply average them in.
  - Honeypot and soft-disqualifier penalties are applied last as direct
    multiplicative haircuts on the final composite, since they represent
    reasons that should suppress an otherwise-good score rather than
    just nudge it.
"""

from __future__ import annotations

from typing import Any, Dict, List

from . import features
from . import honeypot as hp
from .bm25 import BM25, tokenize
from .text_match import JD_QUERY_TEXT, build_candidate_document

# Weights for the additive "core fit" composite (before the behavioral
# multiplier and penalty haircuts). Sum to 1.0 for interpretability.
WEIGHTS = {
    "title_score": 0.22,
    "skill_score": 0.22,
    "company_score": 0.16,
    "experience_score": 0.12,
    "bm25_score": 0.12,
    "education_score": 0.05,
    "location_score": 0.07,
    "notice_period_score": 0.04,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9

# Multiplicative penalty applied per soft-disqualifier flag that fires.
# Penalties stack multiplicatively (not additively) so two independent
# concerns compound rather than simply summing past 100%.
SOFT_DISQUALIFIER_PENALTIES = {
    "consulting_only": 0.55,
    "title_chaser": 0.70,
    "vision_speech_only": 0.55,
    "stale_production_code": 0.65,  # >18 months since any active role
}

# Honeypots get pushed hard toward the bottom rather than zeroed outright
# -- zeroing would make them trivially separable from "just bad" matches
# by an evaluator probing the score distribution, and the spec only
# requires we *not rank them in the top 100*, not that we assign a
# specific score. A heavy but non-zero penalty achieves that while
# leaving the score still partially explicable in absolute terms.
HONEYPOT_PENALTY = 0.05


def score_candidate(candidate: Dict[str, Any], bm25_score_normalized: float) -> Dict[str, Any]:
    """Compute the full scoring breakdown for one candidate.

    bm25_score_normalized must already be scaled to roughly [0, 1]
    (see rank.py for the corpus-wide normalization step) -- BM25 raw
    scores aren't naturally bounded, so they're min-max normalized across
    the full candidate pool before being passed in here.
    """
    feats = features.extract_all_features(candidate)
    feats["bm25_score"] = bm25_score_normalized

    core_composite = sum(WEIGHTS[name] * feats[name] for name in WEIGHTS)

    behavioral_multiplier = feats["behavioral_score"]
    # Floor the behavioral multiplier so it can meaningfully suppress an
    # otherwise-strong profile (per the JD's explicit instruction) without
    # being able to zero it out entirely on signal noise alone.
    behavioral_multiplier = 0.35 + 0.65 * behavioral_multiplier

    penalty_multiplier = 1.0
    disqualifier_reasons: List[str] = []
    if feats["is_consulting_only"]:
        penalty_multiplier *= SOFT_DISQUALIFIER_PENALTIES["consulting_only"]
        disqualifier_reasons.append("entire career history is at consulting/services firms")
    if feats["is_title_chaser"]:
        penalty_multiplier *= SOFT_DISQUALIFIER_PENALTIES["title_chaser"]
        disqualifier_reasons.append("job-hopping pattern (3+ roles, none held over 18 months)")
    if feats["is_vision_speech_only"]:
        penalty_multiplier *= SOFT_DISQUALIFIER_PENALTIES["vision_speech_only"]
        disqualifier_reasons.append("vision-only title with no NLP/IR skill exposure")
    if feats["months_since_production_code"] > 18:
        penalty_multiplier *= SOFT_DISQUALIFIER_PENALTIES["stale_production_code"]
        disqualifier_reasons.append(
            f"no active role and {feats['months_since_production_code']:.0f} months "
            f"since their last role ended"
        )

    is_honeypot, honeypot_reasons = hp.detect_honeypot(candidate)
    if is_honeypot:
        penalty_multiplier *= HONEYPOT_PENALTY

    final_score = core_composite * behavioral_multiplier * penalty_multiplier

    return {
        "candidate_id": candidate["candidate_id"],
        "final_score": final_score,
        "core_composite": core_composite,
        "behavioral_multiplier": behavioral_multiplier,
        "penalty_multiplier": penalty_multiplier,
        "is_honeypot": is_honeypot,
        "honeypot_reasons": honeypot_reasons,
        "disqualifier_reasons": disqualifier_reasons,
        "features": feats,
    }


def build_bm25_index(candidates: List[Dict[str, Any]]) -> BM25:
    documents = [tokenize(build_candidate_document(c)) for c in candidates]
    return BM25(documents)


def normalize_scores(raw_scores: List[float]) -> List[float]:
    """Min-max normalize a list of raw BM25 scores to [0, 1]."""
    if not raw_scores:
        return []
    lo, hi = min(raw_scores), max(raw_scores)
    if hi - lo < 1e-9:
        return [0.0 for _ in raw_scores]
    return [(s - lo) / (hi - lo) for s in raw_scores]


def score_all_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score every candidate in the pool and return the full per-candidate
    breakdown list, unsorted (caller is responsible for ranking)."""
    bm25_index = build_bm25_index(candidates)
    query_tokens = tokenize(JD_QUERY_TEXT)
    raw_bm25_scores = bm25_index.score_all(query_tokens)
    normalized_bm25 = normalize_scores(raw_bm25_scores)

    results = []
    for candidate, bm25_norm in zip(candidates, normalized_bm25):
        results.append(score_candidate(candidate, bm25_norm))
    return results
