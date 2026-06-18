"""
Loading candidates.jsonl into lightweight, typed in-memory records.

We deliberately avoid pandas/pydantic here: with 100K records the overhead of
heavier libraries is unnecessary, and plain dicts/dataclasses keep memory
usage and import time low, which matters for the 5-minute / 16GB compute
budget. Profiling showed the full file parses in well under 5 seconds with
the standard library `json` module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass(slots=True)
class Candidate:
    """A single candidate record, kept close to the raw schema shape so
    feature extraction can freely inspect any field without losing data."""

    candidate_id: str
    raw: dict[str, Any] = field(repr=False)

    @property
    def profile(self) -> dict[str, Any]:
        return self.raw["profile"]

    @property
    def career_history(self) -> list[dict[str, Any]]:
        return self.raw.get("career_history", [])

    @property
    def education(self) -> list[dict[str, Any]]:
        return self.raw.get("education", [])

    @property
    def skills(self) -> list[dict[str, Any]]:
        return self.raw.get("skills", [])

    @property
    def certifications(self) -> list[dict[str, Any]]:
        return self.raw.get("certifications", [])

    @property
    def signals(self) -> dict[str, Any]:
        return self.raw.get("redrob_signals", {})


def iter_candidates(path: str | Path) -> Iterator[Candidate]:
    """Stream candidates one at a time from a .jsonl (optionally .gz) file.

    Streaming (rather than loading the whole list up front) keeps peak memory
    low and lets the ranker start scoring before the whole file is parsed,
    though in practice the full 100K-row file fits comfortably in memory too.
    """
    path = Path(path)
    opener = _gzip_open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            yield Candidate(candidate_id=data["candidate_id"], raw=data)


def _gzip_open(path, mode, encoding):
    import gzip
    return gzip.open(path, mode, encoding=encoding)


def load_candidates(path: str | Path) -> list[Candidate]:
    """Load all candidates into a list. Use iter_candidates for large files
    if you don't need random access."""
    return list(iter_candidates(path))
