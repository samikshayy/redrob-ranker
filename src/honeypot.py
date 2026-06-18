"""
Honeypot and internal-consistency detection.

submission_spec.md Section 7: "The dataset contains a small number
(~80) of honeypot candidates with subtly impossible profiles (e.g., 8
years of experience at a company founded 3 years ago; 'expert'
proficiency in 10 skills with 0 years used)... If your submission ranks
honeypots in the top 10, this is a strong signal that your system isn't
reading profiles -- it's just doing keyword embedding... submissions
with honeypot rate > 10% in top 100 are disqualified."

This module implements exactly the two mechanisms the spec calls out by
example, plus a handful of additional internal-consistency checks found
by direct inspection of candidates.jsonl (see notebooks/ for the
exploratory analysis that surfaced them):

  1. Career-history employment at a named AI-native company that began
     before that company's real-world founding date (verified against
     public sources; see jd_requirements.COMPANY_FOUNDING_YEAR). Found a
     concrete example: a candidate claiming Sarvam AI employment starting
     2021-01-16, three years before Sarvam AI was founded in Aug 2023.

  2. A mismatch between the structured `years_of_experience` field and a
     number-of-years claim stated in the candidate's own free-text
     summary (e.g. "8.0 years of experience" in profile.years_of_experience
     vs "I have 6.3 years of hands-on experience" in profile.summary).
     Found in the same example candidate as (1) above.

  3. Date-arithmetic inconsistency within career_history: a job's
     start_date/end_date span doesn't match its own duration_months
     field by more than a few months.

  4. years_of_experience wildly inconsistent with the sum of
     career_history duration_months (more than ~2.5 years off in either
     direction).

  5. Multiple skills claimed at advanced/expert proficiency with
     duration_months == 0 (the exact "expert in 10 skills with 0 years
     used" example from the spec) -- three or more such skills on one
     profile.

A candidate is flagged as a honeypot if *any* of these checks fires; the
flags are also surfaced individually so reasoning.py can name the
specific inconsistency rather than just saying "looks suspicious".
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Tuple

from . import jd_requirements as jd

TODAY = date(2026, 6, 18)

_YEARS_IN_TEXT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\+?\s*years?\s+of\s+(?:hands-on\s+)?experience",
    re.IGNORECASE,
)


def _parse_date(s):
    if not s:
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def check_company_founding_date(candidate: Dict[str, Any]) -> List[str]:
    """Flag career_history entries that start meaningfully before the
    named company's real-world founding year.

    Empirically (see notebooks/), most named real-world companies in this
    dataset have a 0% violation rate -- the generator respects their
    founding dates exactly -- which is strong evidence that the small set
    of companies where violations *do* occur (CRED, Sarvam AI, Krutrim)
    are deliberately-placed honeypots rather than generator noise.
    However, the gap-size distribution for those violations is mostly
    1-2 years; only a minority are 3+ years, which is the severity the
    spec's own example describes ("8 years of experience at a company
    founded 3 years ago"). We use a >=2 year gap as the flag threshold to
    avoid penalizing what may be off-by-one rounding artifacts at the
    1-year boundary, while still catching the clearly-impossible cases.
    """
    flags = []
    MIN_GAP_YEARS = 2
    for job in candidate.get("career_history", []):
        company = job.get("company")
        founding_year = jd.COMPANY_FOUNDING_YEAR.get(company)
        if founding_year is None:
            continue
        start = _parse_date(job.get("start_date"))
        if start and (founding_year - start.year) >= MIN_GAP_YEARS:
            flags.append(
                f"claims employment at {company} starting {job.get('start_date')}, "
                f"but {company} was founded in {founding_year} "
                f"({founding_year - start.year} years later)"
            )
    return flags


def check_summary_years_mismatch(candidate: Dict[str, Any]) -> List[str]:
    """Flag a mismatch between the structured years_of_experience field
    and any explicit '<N> years of experience' claim in the free-text
    summary."""
    flags = []
    structured_years = candidate["profile"]["years_of_experience"]
    summary = candidate["profile"].get("summary", "")
    for match in _YEARS_IN_TEXT_RE.finditer(summary):
        text_years = float(match.group(1))
        if abs(text_years - structured_years) > 1.0:
            flags.append(
                f"profile.years_of_experience is {structured_years}, but the summary "
                f"text states \"{text_years} years of experience\""
            )
    return flags


def check_duration_date_mismatch(candidate: Dict[str, Any]) -> List[str]:
    """Flag career_history entries whose start/end dates don't match
    their own duration_months field by more than 3 months."""
    flags = []
    for job in candidate.get("career_history", []):
        start = _parse_date(job.get("start_date"))
        end = _parse_date(job.get("end_date")) or TODAY
        if not start:
            continue
        actual_months = (end.year - start.year) * 12 + (end.month - start.month)
        claimed_months = job.get("duration_months", 0) or 0
        if abs(actual_months - claimed_months) > 3:
            flags.append(
                f"{job.get('company')} role lists duration_months={claimed_months}, "
                f"but start/end dates span ~{actual_months} months"
            )
    return flags


def check_total_experience_mismatch(candidate: Dict[str, Any]) -> List[str]:
    """Flag candidates whose years_of_experience disagrees with the sum
    of career_history durations by more than 2.5 years."""
    history = candidate.get("career_history", [])
    if not history:
        return []
    total_months = sum((job.get("duration_months") or 0) for job in history)
    structured_years = candidate["profile"]["years_of_experience"]
    if abs(total_months / 12.0 - structured_years) > 2.5:
        return [
            f"profile.years_of_experience is {structured_years}, but career_history "
            f"entries sum to ~{total_months / 12.0:.1f} years"
        ]
    return []


def check_zero_duration_expert_skills(candidate: Dict[str, Any]) -> List[str]:
    """Flag 3+ skills claimed at advanced/expert proficiency with
    duration_months == 0 -- the exact pattern from the spec's own
    honeypot example."""
    zero_dur_experts = [
        s["name"] for s in candidate.get("skills", [])
        if s.get("duration_months", 0) == 0 and s.get("proficiency") in ("advanced", "expert")
    ]
    if len(zero_dur_experts) >= 3:
        return [
            f"claims advanced/expert proficiency with 0 months of use in "
            f"{len(zero_dur_experts)} skills ({', '.join(zero_dur_experts[:5])}"
            f"{'...' if len(zero_dur_experts) > 5 else ''})"
        ]
    return []


HONEYPOT_CHECKS = (
    check_company_founding_date,
    check_summary_years_mismatch,
    check_duration_date_mismatch,
    check_total_experience_mismatch,
    check_zero_duration_expert_skills,
)


def detect_honeypot(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Run every honeypot check; return (is_honeypot, list_of_reasons)."""
    all_flags: List[str] = []
    for check in HONEYPOT_CHECKS:
        all_flags.extend(check(candidate))
    return (len(all_flags) > 0), all_flags
