# Redrob Ranker — Intelligent Candidate Discovery & Ranking

A transparent, CPU-only ranker that shortlists the top 100 candidates from a
100,000-profile pool for the Redrob AI "Senior AI Engineer — Founding Team"
job description. It is built around one conviction that the JD states outright:
**this is not a keyword-matching problem.** The right answer comes from reasoning
about the gap between what the JD says and what it means, weighing genuine
career substance and behavioural availability over surface-level skill lists,
and refusing to be fooled by the traps deliberately seeded into the dataset.

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Runs end-to-end in **~25 seconds** on a single CPU core, no GPU, no network,
well under the 5-minute / 16 GB budget. The ranking path is **pure Python
standard library** — no embeddings to precompute, no models to load, no
dependencies to resolve.

---

## 1. Problem understanding

The task is to rank candidates for a very specific role, and the organisers
have been unusually explicit (in `job_description.docx` and `submission_spec.md`)
about what separates a real fit from a trap:

- **Title and career history beat keywords.** "A candidate who has all the AI
  keywords listed as skills but whose title is 'Marketing Manager' is not a
  fit." Conversely a genuine Tier-5 candidate "may not use the words 'RAG' or
  'Pinecone'… but if their career history shows they built a recommendation
  system at a product company, they're a fit."
- **Behavioural signals gate availability.** "A perfect-on-paper candidate who
  hasn't logged in for 6 months and has a 5% recruiter response rate is, for
  hiring purposes, not actually available. Down-weight them appropriately."
- **The dataset contains traps:** keyword-stuffers, plain-language Tier-5s,
  behavioural twins, and ~80 **honeypots** with subtly impossible profiles.
  Ranking honeypots into the top 100 above a 10% rate is an automatic
  disqualification.

### What the data actually looks like

Profiling all 100,000 records (see *Data preprocessing* below) revealed a
deliberately layered structure that drives the whole design:

| Dimension | Structure found |
|---|---|
| **Titles** (47 distinct) | A funnel: ~67K off-domain roles (HR Manager, Accountant, Marketing Manager…) → ~24K generic software/dev → ~1.1K real AI/ML titles → **only ~29** elite Senior/Staff/Lead AI/ML/NLP titles. |
| **Companies** (63 distinct) | Three rarity tiers: ~23K-each fictional/placeholder + IT-services filler → 300-3K real Indian product/unicorn companies → 60-90 rare AI-native firms (Sarvam AI, Niramai, Yellow.ai…) → 7-14 FAANG. Rarity *is* the signal. |
| **Institutions** (44 distinct) | Generic filler → known Indian universities → a thin top tier of IITs/IISc/BITS + global elite. Mirrored by the schema's own `tier` field. |
| **Skills** (133 distinct) | Generic web/biz skills at ~12K each (stuffing filler); AI-buzzword skills at ~5K; foundational + cutting-edge terms (Python, PyTorch, QLoRA, BM25, vector DBs) all rare at ~1.3K. Skill *presence* alone is weak; skill *depth* (endorsements, usage duration, verified assessment) is the real signal. |
| **Personas** | Every `summary` is one of 76 number-templated archetypes forming a clean relevance ladder from "Senior AI engineer… retrieval/ranking" down to "[off-domain role]… experimented with ChatGPT". |

The sample submission shipped with the bundle is **intentionally bad** — it
ranks an "HR Manager with 9 AI core skills" at #1 — precisely the keyword-stuffer
trap the JD warns against. Beating it requires reading profiles, not counting
keywords.

---

## 2. Methodology

Each candidate is scored by combining five interpretable components into a base
fit, applying a behavioural multiplier, then subtracting soft disqualifier
penalties and a dominant honeypot penalty:

```
base_fit  =  0.22 · title_fit
          +  0.28 · skill_fit          (trust-adjusted)
          +  0.34 · narrative_fit       (largest weight — career substance)
          +  0.16 · experience_fit

base_fit *= (0.7 + 0.3 · location_fit)          # soft locational nudge
base_fit *= behavioural_availability_multiplier  # JD-mandated availability gate
base_fit *= (1 − soft_disqualifier_penalty)      # stacking JD "do NOT want" list
final     = base_fit · (1 − honeypot_penalty)    # near-fatal for impossible profiles
```

The narrative component carries the **largest weight** by design, because the
JD repeatedly stresses that *evidence of having shipped real retrieval/ranking
systems* matters more than a tidy skills list. Title is the decisive guard
against keyword-stuffers (an off-domain title floors the score regardless of
skills), and the skill trust-multiplier catches lazy stuffing (an "expert" claim
with zero endorsements/duration and a low Redrob assessment score is heavily
discounted).

### Why a feature-based ranker, not embeddings or an LLM

1. **Compute budget.** The ranking step must finish in 5 minutes, CPU-only, no
   network, for 100K candidates. An LLM-per-candidate approach is explicitly
   called out in the spec as a non-starter; even local embedding models add
   latency and memory for little gain here.
2. **The signal is structural, not lexical.** The discriminating information
   lives in title, company tier, career-narrative substance, and verified skill
   depth — not in surface word overlap. A dense retriever would actually be
   *more* susceptible to the keyword-stuffer and behavioural-twin traps, which
   are lexically similar to real fits.
3. **Explainability and defensibility.** Stage 4 reviews reasoning quality and
   Stage 5 is a defend-your-work interview. Every number in the final score
   traces to a named, human-readable feature, so each ranking decision can be
   explained and defended.

---

## 3. System architecture

```
candidates.jsonl
      │
      ▼
┌─────────────────────┐   src/redrob_ranker/data.py
│ data loader          │   stream JSONL → lightweight Candidate records
└─────────┬───────────┘
          ▼
┌─────────────────────┐   src/redrob_ranker/features.py
│ feature extraction   │   5 feature groups + behavioural + location,
│                      │   using jd_config.py (JD knowledge) and
│                      │   reference_data.py (company/institution tables)
└─────────┬───────────┘
          ▼
┌─────────────────────┐   src/redrob_ranker/scoring.py
│ scoring              │   weighted combine → behavioural × → penalties →
│                      │   honeypot demotion → final_score + ScoreBreakdown
└─────────┬───────────┘
          ▼
┌─────────────────────┐   src/redrob_ranker/reasoning.py
│ reasoning generator  │   1-2 sentence justification from the breakdown,
│                      │   facts-only, varied, concern-surfacing
└─────────┬───────────┘
          ▼
┌─────────────────────┐   rank.py
│ rank + emit CSV      │   sort (score desc, id asc), top 100, write CSV
└─────────────────────┘
      │
      ▼
  submission.csv   ✓ passes validate_submission.py
```

| File | Responsibility |
|---|---|
| `rank.py` | CLI entry point; orchestration, sort, tie-break, CSV emission. |
| `src/redrob_ranker/data.py` | Streaming JSONL/`.gz` loader → `Candidate` records. |
| `src/redrob_ranker/jd_config.py` | The JD encoded as data: experience band, skill clusters, title tiers, narrative phrases, location prefs. **The one place to change if the JD changes.** |
| `src/redrob_ranker/reference_data.py` | Hand-curated, auditable tables: company tiers, verified founding years (honeypot detection), institution tiers. |
| `src/redrob_ranker/features.py` | Five feature groups + behavioural + location extraction. |
| `src/redrob_ranker/scoring.py` | Combines features into the final explainable score. |
| `src/redrob_ranker/reasoning.py` | Generates the per-candidate `reasoning` string. |
| `tests/test_ranker.py` | Unit + integration tests (honeypots, format, tie-break, reasoning). |

---

## 4. Data preprocessing

Preprocessing is intentionally light — the schema is clean and consistent, so
the value is in *understanding* the data, not reshaping it.

- **Loading.** Candidates are streamed one line at a time from `candidates.jsonl`
  (or a gzipped `.jsonl.gz`) using the standard-library `json` module — no
  pandas, no schema-validation library. The full file parses in a few seconds
  and the whole pool fits comfortably in well under 16 GB.
- **Dates** are parsed to `datetime.date`; all recency/tenure math uses a fixed
  snapshot date (2026-06-18, the dataset's signal horizon) for reproducibility.
- **Normalisation.** Company, skill, and institution names are matched against
  the dataset's small *closed* vocabularies (63 companies, 133 skills, 44
  institutions), so exact/case-folded lookups are reliable — no fuzzy matching
  needed in the hot path.
- **No imputation of missing optional fields** (certifications, languages,
  skill assessments); their absence is itself treated as signal where relevant
  (e.g. having *any* verified skill assessment is a small positive engagement
  signal, since assessments are effortful and only ~24% of candidates have one).

---

## 5. Feature engineering

Every feature is something a human recruiter could point to and explain.

**Title / seniority fit.** Current title is mapped to a 4-tier ladder
(`jd_config.TITLE_TIER_*`), with a smooth experience-band curve peaking across
the JD's stated 5-9 years and tapering outside it (a soft curve, not a hard
gate, because the JD calls the band "a range, not a requirement"). Title is the
single hardest-to-fake signal of what someone actually does day-to-day.

**Trust-adjusted skill coverage.** Must-have clusters (embeddings/retrieval,
vector-DB/hybrid-search, Python, ranking-eval) and nice-to-have clusters
(fine-tuning, LTR models, distributed systems, LLM core) are scored by the
*best trustworthy* skill in each. Crucially, a skill claim is weighted by
proficiency **tempered by evidence**: endorsements, months of usage, and — where
it exists — Redrob's own platform assessment score, which is blended in heavily
because it is verified rather than self-reported. A claimed-"expert" skill with
zero endorsements, zero duration, and a low assessment score is discounted
toward nothing. Skills whose assessment contradicts the claimed proficiency add
an explicit overclaim penalty.

**Career-narrative substance.** Free-text `career_history` descriptions are
scanned for three phrase families — production ownership ("shipped", "owned the",
"deployed", "in production"), retrieval/ranking depth ("retrieval", "ranking",
"embedding", "learning-to-rank", "recommendation"), and evaluation rigour
("NDCG", "MRR", "A/B test", "offline-online", "p95") — and combined with the
**best employer tier** seen across the career (FAANG > AI-native > product >
consulting > filler). This is what lets a "plain-language Tier-5" with no
buzzwords but real shipped systems rank correctly.

**Behavioural availability** (from `redrob_signals`). A multiplicative modifier
blends recruiter-response rate, last-active recency (smooth decay, not a cliff),
open-to-work flag, notice period, and interview-completion rate. Per the JD's
explicit instruction, a perfect-on-paper but unavailable candidate is
down-weighted; an engaged, responsive one gets a modest boost. It is a
*modifier*, never the dominant term.

**Location fit.** Pune/Noida preferred, other Tier-1 Indian cities welcome,
outside-India case-by-case (no visa sponsorship) — a soft multiplier, not a
filter, matching the JD's flexible stance.

**Disqualifier features** (the JD's explicit "do NOT want" list), applied as
*soft, stacking* penalties rather than hard cuts: keyword-stuffer pattern
(off-domain title + many AI skills + zero AI career narrative), entire career at
IT-services/consulting firms, CV/speech-only with no NLP/IR overlap, and the
"recent-LangChain-only dabbler" archetype.

---

## 6. Honeypot detection (the integrity layer)

Honeypots are *subtly impossible* profiles forced to relevance tier 0 in the
ground truth; ranking them highly is a Stage-3 disqualifier. We detect them
deterministically and demote them near-fatally. Detected impossibility classes:

1. **Employment predates the company's founding year.** Career history claims a
   role starting before the company verifiably existed. Founding years for the
   recent, rare AI-native/product companies are hand-verified and stored in
   `reference_data.COMPANY_FOUNDING_YEAR`. *Confirmed example:* a profile
   claiming "Sarvam AI" from 2021, when Sarvam AI was founded in August 2023.
2. **Structured years contradict the summary text.** `years_of_experience`
   differs from the years stated in the candidate's own `summary` by ≥3 years
   (or a seniority-breaking gap on a senior title). *Confirmed example:*
   `years_of_experience = 2.9` on a "Senior Machine Learning Engineer" whose
   summary says "6.3 years".
3. **Per-role duration vs its own dates** disagree by more than ~6 months.
4. **Tenure sum exceeds total experience** by an impossible margin.
5. **Multiple expert/advanced skills with zero usage duration** — the spec's
   literal "'expert' proficiency in 10 skills with 0 years used" example.

Any single hard flag applies a ≥0.92 multiplicative penalty (saturating toward
0.985 as flags accumulate), pushing flagged profiles far below every clean
candidate. **Result: 0 honeypots in the top 100** on the released pool, verified
by an independent audit broader than the scorer's own rules.

---

## 7. Reasoning generation

The `reasoning` column is built directly from each candidate's `ScoreBreakdown`,
targeting all six Stage-4 checks:

- **Specific facts** — real title, company, years, response rate, GitHub score,
  recruiter saves, etc., read from the profile.
- **JD connection** — phrases like "matching the JD's core ask", "within the
  JD's buy-out window", "the JD's hybrid cadence".
- **Honest concerns** — genuine gaps (long notice, low recency, overclaimed
  skills, off-band experience, not-open-to-work) are surfaced, not hidden.
- **No hallucination** — there is no code path that invents a skill, employer,
  or number; everything comes from the candidate object.
- **Variation** — positive closers are assembled from a pool of candidate-
  specific highlights with a deterministic per-candidate rotation, so a random
  sample reads as substantively different (the top 100 use ~48 distinct closing
  templates, not one).
- **Rank consistency** — tone is conditioned on the score/tier, so high ranks
  read positively and concerns cluster lower down.

Example (rank 1): *"Search Engineer at Sarvam AI with 7.6 years; strong direct
match to the role, and career history at Apple describes hands-on ownership of
retrieval/ranking work in production, matching the JD's core ask. In active
recruiter demand (60 saves in the last 30 days); strong open-source/GitHub
activity (score 61/100)."*

---

## 8. Evaluation strategy

There is no public leaderboard, so validation is methodological rather than
score-chasing:

- **Format validation.** Output is checked against the official
  `validate_submission.py` on every run (exactly 100 rows, unique ranks 1-100,
  non-increasing scores, ties broken by `candidate_id` ascending, all IDs real).
  The tie-break is guaranteed by rounding scores to the emitted precision
  *before* sorting on `(score desc, id asc)`.
- **Honeypot audit.** An independent impossibility scan (broader than the
  scorer's own rules) confirms 0 honeypots leak into the top 100.
- **Construct validity by inspection.** The top of the ranking is dominated by
  senior retrieval/ranking/ML titles at FAANG and AI-native companies in the
  5-9 year band; the keyword-stuffer archetypes that top the sample submission
  are correctly floored; the rank-100 boundary is a dense, defensible cluster of
  genuinely qualified candidates.
- **Unit + integration tests** (`tests/test_ranker.py`) lock in the behaviours
  tied to each elimination stage: honeypot demotion, format + tie-break,
  strong-beats-stuffer ordering, and facts-only reasoning.

The hidden ground truth is scored with NDCG@10 (0.50), NDCG@50 (0.30), MAP
(0.15), P@10 (0.05). Because the metrics weight the top-10 most heavily, the
design deliberately invests in getting the elite tier and its ordering right,
and in never letting a honeypot reach it.

---

## 9. How to run

**Requirements:** Python 3.9+. No third-party packages needed for ranking.

```bash
# 1. Produce the submission (single command — the Stage-3 reproduce command)
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
#    also accepts a gzipped pool:  --candidates ./candidates.jsonl.gz

# 2. Validate against the official validator
python validate_submission.py ./submission.csv     # -> "Submission is valid."

# 3. (optional) run the test suite
pip install -r requirements-dev.txt
python -m pytest tests/ -q
#    or, with no pytest installed:
python tests/test_ranker.py
```

Place the provided `candidates.jsonl` (not committed to this repo; see
`.gitignore`) anywhere and point `--candidates` at it.

### Sandbox

The single `rank.py` command is all a hosted sandbox needs. For the required
demo link, any of these works unmodified: a Colab notebook that pip-installs
nothing and runs the command on a ≤100-row sample; a HuggingFace Space /
Streamlit app that uploads a small sample and calls `rank.py`; or
`docker run` on a minimal `python:3.11-slim` image with this repo copied in.

---

## 10. Limitations & honest notes

- The company founding-year and tier tables are hand-curated for this dataset's
  small, closed vocabulary. That is reliable here and fully auditable, but it is
  a lookup table, not a learned model — it would need extending for a different
  company universe.
- Disqualifiers and honeypot rules are conservative by choice: they only fire on
  genuine contradictions, accepting that a few cleverly-constructed honeypots
  without a hard internal impossibility could slip through, rather than risk
  demoting real strong candidates with false positives.
- Without ground-truth labels, component weights were set from the JD's stated
  priorities and validated by inspection, not tuned against a held-out set.
