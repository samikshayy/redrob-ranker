"""
Streaming loader for the Redrob candidate pool.

Reads candidates.jsonl (or candidates.jsonl.gz) into a list of plain dicts.
Kept deliberately dependency-free (no pandas) so the ranking step has the
smallest possible footprint and stays well under the compute budget
(5 min wall-clock, 16 GB RAM, CPU only, no network) defined in
submission_spec.md Section 3.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator, Union


def _open_any(path: Union[str, Path]):
    """Open a plain or gzip-compressed JSONL file transparently."""
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: Union[str, Path]) -> Iterator[dict]:
    """Yield one candidate dict per non-empty line."""
    with _open_any(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_candidates(path: Union[str, Path]) -> list:
    """Load the full candidate pool into memory as a list of dicts.

    The full 100K-candidate pool is ~465 MB uncompressed JSON, which loads
    in well under 15 seconds and well under 2 GB RSS on a typical laptop --
    comfortably inside the 5 min / 16 GB budget even before any feature
    computation happens.
    """
    return list(iter_candidates(path))
