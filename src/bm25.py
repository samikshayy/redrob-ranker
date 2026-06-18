"""
A small, self-contained BM25 implementation.

We deliberately do not depend on `rank-bm25` or any embedding library:
the compute constraints (CPU only, no network, 16 GB, 5 min for the full
100K pool) make a dependency-light classical IR method the safer choice,
and BM25 is exactly what the JD itself calls out as the baseline to
hybridize against ("it's mostly BM25 + rule-based scoring"). Using it
ourselves for the free-text half of the match keeps the system legible
and trivially fast.

This implementation follows the standard Okapi BM25 formula (Robertson &
Zaragoza) with the usual k1/b parameters. Tokenization is a simple
lowercase + alnum-word regex split, which is enough for matching JD
phrases like "embeddings retrieval ranking" against candidate prose --
we are not trying to out-perform a real search engine, just get a fast,
auditable relevance signal to combine with the structured features.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

# Generic English stopwords plus a few corpus-specific filler words that
# would otherwise dominate term frequency without carrying any signal
# about AI/ML/IR fit.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on",
    "for", "with", "at", "by", "from", "as", "is", "are", "was", "were",
    "be", "been", "being", "this", "that", "these", "those", "i", "my",
    "me", "we", "our", "you", "your", "it", "its", "their", "they", "have",
    "has", "had", "do", "does", "did", "not", "no", "so", "than", "then",
    "also", "most", "more", "very", "can", "could", "would", "should",
    "will", "shall", "into", "across", "about", "over", "years", "year",
    "experience", "role", "roles", "work", "working", "worked",
}


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25:
    """Okapi BM25 over a fixed corpus of pre-tokenized documents."""

    def __init__(self, corpus_tokens: Sequence[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_doc_len = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 0.0

        self.doc_freqs: List[Counter] = [Counter(doc) for doc in corpus_tokens]

        # Document frequency per term (number of docs containing the term).
        df: Counter = Counter()
        for doc in corpus_tokens:
            for term in set(doc):
                df[term] += 1
        self.df = df

        # Inverse document frequency, BM25 variant (always >= 0 in
        # practice for corpora where no term appears in literally every
        # document, which holds here).
        self.idf = {}
        n = self.corpus_size
        for term, freq in df.items():
            self.idf[term] = math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)

    def score(self, query_tokens: Iterable[str], doc_index: int) -> float:
        """BM25 score of a single document against the query terms."""
        score = 0.0
        freqs = self.doc_freqs[doc_index]
        dl = self.doc_lens[doc_index]
        if dl == 0:
            return 0.0
        denom_norm = self.k1 * (1 - self.b + self.b * dl / self.avg_doc_len) if self.avg_doc_len else self.k1
        for term in query_tokens:
            if term not in freqs:
                continue
            idf = self.idf.get(term, 0.0)
            f = freqs[term]
            score += idf * (f * (self.k1 + 1)) / (f + denom_norm)
        return score

    def score_all(self, query_tokens: Sequence[str]) -> List[float]:
        """BM25 score of every document in the corpus against the query."""
        # Precompute per-term idf lookups once; iterate doc-major so we
        # only touch documents that actually contain at least one query
        # term (sparse, much faster than the naive O(N*Q) loop for a
        # short JD query against 100K candidate documents).
        scores = [0.0] * self.corpus_size
        unique_terms = set(query_tokens)
        for term in unique_terms:
            idf = self.idf.get(term)
            if idf is None or idf <= 0:
                continue
            for doc_index, freqs in enumerate(self.doc_freqs):
                f = freqs.get(term)
                if not f:
                    continue
                dl = self.doc_lens[doc_index]
                denom_norm = (
                    self.k1 * (1 - self.b + self.b * dl / self.avg_doc_len)
                    if self.avg_doc_len else self.k1
                )
                scores[doc_index] += idf * (f * (self.k1 + 1)) / (f + denom_norm)
        return scores
