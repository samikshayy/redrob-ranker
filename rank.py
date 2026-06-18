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

    # Sort by score desc, tie-break by candidate_id ascending (matches the
    # validator's required tie-break rule exactly).
    scored.sort(key=lambda pair: (-pair[1].final_score, pair[0].candidate_id))

    top = scored[: args.top_n]

    rows = []
    for rank, (candidate, breakdown) in enumerate(top, start=1):
        reasoning = generate_reasoning(candidate, breakdown)
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "rank": rank,
                "score": round(breakdown.final_score, 4),
                "reasoning": reasoning,
            }
        )

    # Enforce monotonically non-increasing scores by rank, breaking any
    # floating-point ties deterministically (validator requires this).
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
