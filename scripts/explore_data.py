#!/usr/bin/env python3
"""
explore_data.py — reproduce the dataset profiling that informed the curated
lookup tables in src/redrob_ranker/reference_data.py and jd_config.py.

This is a development/analysis utility, NOT part of the ranking path. It prints
the distributions that justify the design:
  * title frequency funnel (47 distinct titles)
  * company rarity tiers (63 distinct companies)
  * institution tiers (44 distinct institutions)
  * skill frequency tiers (133 distinct skills)
  * behavioural-signal ranges
  * a count of internally-impossible (honeypot-like) profiles

Usage:
    python scripts/explore_data.py --candidates ./candidates.jsonl
"""

import argparse
import collections
import json
import re
import statistics
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from redrob_ranker.reference_data import COMPANY_FOUNDING_YEAR  # noqa: E402

TODAY = date(2026, 6, 18)
_YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", re.IGNORECASE)


def _pdate(s):
    try:
        return date(*[int(x) for x in s.split("-")])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    titles = collections.Counter()
    companies = collections.Counter()
    institutions = collections.Counter()
    skills = collections.Counter()
    resp_rates, days_inactive = [], []
    impossible = 0

    n = 0
    with open(args.candidates, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            n += 1
            p = c["profile"]
            titles[p["current_title"]] += 1
            for j in c.get("career_history", []):
                companies[j["company"]] += 1
            for e in c.get("education", []):
                institutions[e["institution"]] += 1
            for s in c.get("skills", []):
                skills[s["name"]] += 1

            sig = c.get("redrob_signals", {})
            resp_rates.append(sig.get("recruiter_response_rate", 0) or 0)
            la = _pdate(sig.get("last_active_date", ""))
            if la:
                days_inactive.append((TODAY - la).days)

            # quick impossibility check (mirrors the scorer's integrity logic)
            yoe = p.get("years_of_experience")
            flagged = False
            for j in c.get("career_history", []):
                fy = COMPANY_FOUNDING_YEAR.get(j["company"])
                sd = _pdate(j.get("start_date"))
                if fy and sd and sd.year < fy:
                    flagged = True
            tv = _YEARS.findall(p.get("summary", ""))
            if tv and isinstance(yoe, (int, float)) and abs(float(tv[0]) - yoe) >= 3.0:
                flagged = True
            if flagged:
                impossible += 1

    def show(name, counter):
        print(f"\n=== {name}: {len(counter)} distinct ===")
        for k, v in counter.most_common(args.top):
            print(f"  {v:>6}  {k}")

    print(f"Total candidates: {n}")
    show("Titles", titles)
    show("Companies", companies)
    show("Institutions", institutions)
    show("Skills", skills)
    print("\n=== Behavioural signals ===")
    print(f"  recruiter_response_rate: mean={statistics.mean(resp_rates):.2f} "
          f"median={statistics.median(resp_rates):.2f}")
    if days_inactive:
        print(f"  days inactive: mean={statistics.mean(days_inactive):.0f} "
              f"| >180d: {sum(d > 180 for d in days_inactive)}")
    print(f"\n=== Internally-impossible (honeypot-like) profiles: {impossible} ===")


if __name__ == "__main__":
    main()
