"""
Reference data derived from analysis of the candidates.jsonl pool (100K records).

These lookup tables encode facts discovered by profiling the dataset before any
ranking logic was written (see notebooks/01_data_exploration.ipynb for the
analysis that produced them). They are intentionally hand-curated rather than
learned, because:

  1. The dataset only contains 63 distinct employers and 44 distinct
     institutions, so a lookup table is both feasible and more reliable than a
     learned embedding for this specific (small, closed) vocabulary.
  2. Hand-curated tables are transparent and auditable, which matters for the
     "explainable" requirement and for defending design choices at Stage 5.

CONSULTING_ONLY_EMPLOYERS / FILLER_EMPLOYERS / PRODUCT_EMPLOYERS / AI_NATIVE_EMPLOYERS:
    Built from frequency analysis: the 100K pool draws career history from only
    63 companies. There is a sharp three-tier split by frequency:
      - ~23K mentions each: fictional placeholders (Pied Piper, Hooli, Stark
        Industries, Wayne Enterprises, Acme Corp, Globex Inc, Dunder Mifflin,
        Initech) and large Indian IT-services firms (Infosys, Wipro, TCS).
        These are filler/noise employers used to pad off-domain candidates.
      - 300-3000 mentions each: real, well-known Indian product/unicorn
        companies (Swiggy, Razorpay, CRED, Zomato, Flipkart, Paytm, etc.) and
        more services firms (Capgemini, HCL, Accenture, Cognizant, Tech
        Mahindra, Mphasis).
      - 60-90 mentions each: rare, real Indian AI-native companies (Sarvam AI,
        Niramai, Mad Street Den, Krutrim, Yellow.ai, etc.)
      - 7-14 mentions each: FAANG/global tier (Google, Meta, Amazon, Microsoft,
        Apple, Netflix, Salesforce, Uber, Adobe, LinkedIn).
    The rarity of a company in the dataset is a deliberate signal: the rarer
    the company, the more it signals a "needle in the haystack" profile.

COMPANY_FOUNDING_YEAR:
    Real-world founding years for the rare AI-native companies in the dataset,
    verified via web search. Used to catch a specific honeypot pattern in the
    spec ("8 years of experience at a company founded 3 years ago"): a
    candidate's career_history claims employment at one of these companies
    starting before the company actually existed. Only includes companies
    where the founding year is well-corroborated across multiple sources;
    ambiguous cases (e.g. Mad Street Den, reported as both 2013 and 2016
    depending on source) are deliberately left out to avoid false positives.
"""

from __future__ import annotations

FILLER_EMPLOYERS = {
    # Fictional placeholder companies used as padding for off-domain candidates.
    "Pied Piper", "Hooli", "Stark Industries", "Wayne Enterprises",
    "Acme Corp", "Globex Inc", "Dunder Mifflin", "Initech",
}

CONSULTING_EMPLOYERS = {
    # Indian IT-services / global consulting firms. The JD explicitly flags
    # candidates whose *entire* career has been at these firms as a soft
    # disqualifier ("we've had bad fit experiences in both directions"),
    # while noting that *currently* being at one is fine if there is prior
    # product-company experience elsewhere in the history.
    "Infosys", "Wipro", "TCS", "Capgemini", "HCL", "Accenture",
    "Cognizant", "Tech Mahindra", "Mphasis", "Genpact AI",
}

# Real, well-known Indian/global product companies and unicorns. Working at
# one of these is a positive "product company, not pure services" signal.
PRODUCT_EMPLOYERS = {
    "Swiggy", "Razorpay", "CRED", "Zomato", "Flipkart", "Meesho", "Nykaa",
    "InMobi", "BYJU'S", "PolicyBazaar", "Ola", "Zoho", "Vedantu", "Paytm",
    "Unacademy", "PharmEasy", "upGrad", "Freshworks", "PhonePe", "Dream11",
}

# Rare, real Indian AI-native companies. These are the strongest possible
# "product company + AI-native" signal short of FAANG.
AI_NATIVE_EMPLOYERS = {
    "Genpact AI", "Glance", "Rephrase.ai", "Aganitha", "Niramai", "Saarthi.ai",
    "Sarvam AI", "Mad Street Den", "Observe.AI", "Krutrim", "Wysa", "Haptik",
    "Verloop.io", "Yellow.ai", "Locobuzz",
}

# Global tier-1 tech companies. Extremely rare in this dataset (7-14 mentions
# each out of 100K candidates), strongest possible employer signal.
FAANG_TIER_EMPLOYERS = {
    "Google", "Netflix", "Amazon", "Salesforce", "Uber", "Meta", "Adobe",
    "Microsoft", "Apple", "LinkedIn",
}

# Verified real-world founding years, used for the "company founded after
# claimed employment start" honeypot check. Only companies with strong,
# cross-corroborated evidence are included.
COMPANY_FOUNDING_YEAR = {
    "Sarvam AI": 2023,
    "Krutrim": 2023,
    "Niramai": 2016,
    "Haptik": 2013,
    "Yellow.ai": 2016,
}

# Institution tiers, corroborating the schema's own `tier` field (tier_1 ..
# tier_4 / unknown). The schema field is generally trustworthy on its own;
# this set exists only as a fallback / sanity check for institutions where
# `tier` might be missing.
ELITE_INSTITUTIONS = {
    "IIT Roorkee", "IIT Kharagpur", "IIT Delhi", "IIT Bombay", "IIT Madras",
    "IIT Guwahati", "IISc Bangalore", "BITS Pilani", "NIT Warangal",
    "NIT Surathkal", "IIIT Hyderabad",
    "Carnegie Mellon University", "Stanford University",
    "Massachusetts Institute of Technology", "Georgia Tech", "UC Berkeley",
}
