#!/usr/bin/env python3
"""
rank.py -- produce the top-100 ranked submission CSV for the Redrob
Intelligent Candidate Discovery & Ranking Challenge.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Runs entirely on CPU, makes no network calls, and comfortably fits the
5-minute / 16GB compute budget (typical runtime: well under a minute on
100K candidates on a single laptop core; see README for measured numbers).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker.data import iter_candidates  # noqa: E402
from redrob_ranker.reasoning import generate_reasoning  # noqa: E402
from redrob_ranker.scoring import score_candidate  # noqa: E402

TOP_N = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl (or .jsonl.gz)")
    parser.add_argument("--out", required=True, help="Path to write the ranked submission CSV")
    parser.add_argument(
        "--top-n", type=int, default=TOP_N, help="Number of candidates to rank (default: 100)"
    )
    args = parser.parse_args()

    t0 = time.time()

    scored = []
    n_seen = 0
    for candidate in iter_candidates(args.candidates):
        breakdown = score_candidate(candidate)
        scored.append((candidate, breakdown))
        n_seen += 1

    t_scored = time.time()
    print(f"Scored {n_seen} candidates in {t_scored - t0:.2f}s", file=sys.stderr)

    # Round scores to the precision we actually emit (4 dp) BEFORE sorting, so
    # that two candidates who round to the same printed score are treated as a
    # genuine tie and ordered by candidate_id ascending -- exactly what the
    # validator checks. Sorting on the raw float first and rounding afterwards
    # can manufacture ties between adjacent ranks whose ids are out of order.
    SCORE_DP = 4
    ranked = [
        (round(breakdown.final_score, SCORE_DP), candidate.candidate_id, candidate, breakdown)
        for candidate, breakdown in scored
    ]
    # Primary: rounded score desc. Secondary tie-break: candidate_id ascending.
    ranked.sort(key=lambda r: (-r[0], r[1]))

    top = ranked[: args.top_n]

    rows = []
    for rank, (score, cid, candidate, breakdown) in enumerate(top, start=1):
        reasoning = generate_reasoning(candidate, breakdown)
        rows.append(
            {
                "candidate_id": cid,
                "rank": rank,
                "score": score,
                "reasoning": reasoning,
            }
        )

    # Scores are already non-increasing by construction (we sorted on the
    # rounded score). This loop is a defensive guarantee against any
    # floating-point representation surprise; because rows are already in
    # (score desc, id asc) order, clamping a value to its predecessor cannot
    # create an id-ordering violation within an equal-score run.
    for i in range(1, len(rows)):
        if rows[i]["score"] > rows[i - 1]["score"]:
            rows[i]["score"] = rows[i - 1]["score"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)

    t_done = time.time()
    print(f"Wrote {len(rows)} rows to {out_path} in {t_done - t_scored:.2f}s", file=sys.stderr)
    print(f"Total runtime: {t_done - t0:.2f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
