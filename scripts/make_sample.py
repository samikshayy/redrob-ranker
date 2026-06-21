#!/usr/bin/env python3
"""
make_sample.py — write the first N candidates from the full pool to a small
JSONL file, for use as the sandbox/demo input (the spec only requires the
sandbox to handle a <=100-candidate sample).

Usage:
    python scripts/make_sample.py --candidates ./candidates.jsonl \
        --out ./sample_pool.jsonl --n 100
"""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    written = 0
    with open(args.candidates, encoding="utf-8") as fin, \
            open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            fout.write(line if line.endswith("\n") else line + "\n")
            written += 1
            if written >= args.n:
                break
    print(f"Wrote {written} candidates to {args.out}")


if __name__ == "__main__":
    main()
