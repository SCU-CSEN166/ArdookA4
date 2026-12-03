"""Retrieval-augmented Fit judge: rate a grant with the most similar already-rated grants as worked examples.

The checklist (checklist.py + rules.py) is good at hard eligibility facts but rates Fit from coarse theme
categories. The direct judge (backends.DIRECT_INSTRUCTIONS) judges Fit better but has no reference for how
the organization's staff rate grants. This judge adds that reference:

  1. pool      grants with a known rating and a one-line reason: the sponsor's rated rows (Fit plus their
               "Why It Fits" / "Key Concern" notes) and the synthetic pool split (label plus its deciding fact)
  2. retrieve  the k pool grants most similar to the new one (MiniLM sentence embeddings, cosine similarity),
               never the grant itself (leave-one-out, so dev scores aren't inflated)
  3. judge     the model rates the grant given the profile, the lead rules and those k examples
  4. vote      optionally n samples at temperature > 0; the majority wins and its share is the confidence

Answers are cached like the checklist's, keyed by the prompt, so re-scoring costs nothing.
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import AnswerCache
from .checklist import parse_json_answer
from .data import THEME_ALIGNMENT, _clean, grant_text, map_alignment, map_fit
from .profile import REPO_ROOT, profile_summary

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TIERS = ("Low", "Moderate", "High")

JUDGE_INSTRUCTIONS = """You screen grant listings for one organization and rate how good a lead each grant is.

Rate with one of:
- High: what the grant funds is at the core of the organization's mission, and nothing stated in the listing rules it out.
- Moderate: related but not core, or the decision depends on a fact the profile leaves unknown.
- Low: off-mission, or a requirement stated in the listing clearly rules the organization out (applicant type,
  a location it doesn't work in, a revenue, age or size minimum a new venture can't meet).

Only use requirements the listing actually states. An unknown fact is a reason for Moderate, not Low.
The examples are similar grants the organization's staff already rated; follow how they rate, but judge this grant on its own text.

Return only JSON: {"fit": "High" | "Moderate" | "Low", "reason": "<one short sentence naming the deciding fact>"}"""


# The "alignment" definition (run_judge.py --definition alignment). The sponsor's sheet rates Fit as mission
# alignment and lists disqualifiers and doubts separately ("Key Concern"): it rated a nonprofit-only program
# Strong, and one label reads "Strong thematic fit; low practical fit". The lead definition above folds those
# concerns into Fit, so it disagrees with the sponsor by design. Here they go into "concern" instead, and
# "rules_out" keeps the lead decision (can the organization apply at all?) that the TA's hidden test scores.
ALIGNMENT_INSTRUCTIONS = """You screen grant listings for one organization and rate how well each grant fits it, the way its staff do.

Rate fit: how closely what the grant funds, and who it is meant for, matches the organization's mission and profile.
Rate it as if the organization could apply. These never lower the rating; name the most important one as the concern:
who may apply (legal form, location, residency), revenue, age or size minimums, fees, deadlines, whether a round is
currently open, unknown or unverified facts, and the form of support (cash, credits, mentoring, a cohort).

- High: the grant funds what is at the core of the organization's mission or profile.
- Moderate: related to the mission but not core, or only part of the grant fits.
- Low: the grant funds something off-mission for this organization.

Separately, say whether a requirement stated in the listing clearly rules the organization out, given the facts in its
profile. Approximate facts count: an organization described as new, early-stage or with little or no revenue can't meet
a minimum of revenue, years in business or staff, and when only one kind of applicant may apply (nonprofits only,
faith-based organizations only, a listed country only), any other kind is ruled out. Only a fact the profile says
nothing about is unknown, and an unknown fact never rules it out.

The examples are similar grants the organization's staff already rated; follow how they rate, but judge this grant on its own text.

Return only JSON: {"fit": "High" | "Moderate" | "Low", "reason": "<one short sentence on the mission match>", "concern": "<the most important practical concern, or empty>", "rules_out": true | false}"""

DEFINITIONS = ("lead", "alignment")


@dataclass
class Example:
    text: str
    label: str
    reason: str
    source: str


def judge_profile_text(profile_path: Path) -> str:
    """The profile's descriptive sections plus its lead rules (the direct baseline leaves the rules out)."""
    text = Path(profile_path).read_text(encoding="utf-8")
    rules = re.search(r"^## Lead rules\n(.*?)(?=^#+ )", text, re.DOTALL | re.MULTILINE)
    extra = f"\n\n## Lead rules\n{rules.group(1).strip()}" if rules else ""
    return re.sub(r"\s*\[S\] rows? [\d, –-]+", "", profile_summary(profile_path) + extra)


def sponsor_examples(path: Path, rows: tuple[int, int], definition: str = "lead") -> list[Example]:
    """The sponsor's rated rows, with their own reasoning as the example's reason. Under the alignment definition
    the conditional ratings ('Excellent only if nonprofit') count too, with the sheet's wording in the reason."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    order = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    out = []
    for idx in df.index[order.notna()]:
        row, number = df.loc[idx], int(order[idx])
        raw_fit = _clean(row.get("Fit", ""))
        label = map_alignment(raw_fit) if definition == "alignment" else map_fit(raw_fit)
        if not (rows[0] <= number <= rows[1]) or not label:
            continue
        fields = {c: _clean(row[c]) for c in ("Program", "Type", "Amount / Benefit", "Deadline", "Core Requirements")
                  if _clean(row[c])}
        why = _clean(next((row[c] for c in row.index if c.startswith("Why It Fits")), ""))
        concern = _clean(row.get("Key Concern / Disqualifier", ""))
        rated = f"rated '{raw_fit}'" if definition == "alignment" and not map_fit(raw_fit) else ""
        reason = "; ".join(p for p in (why, rated, f"concern: {concern}" if concern else "") if p)
        out.append(Example(grant_text(fields), label, reason[:300], "sponsor"))
    return out


def synthetic_examples(path: Path, split: str = "pool", definition: str = "lead") -> list[Example]:
    """Synthetic pool grants. Under the alignment definition the label comes from the grant's theme (core, adjacent
    or off-mission), and a disqualifying fact becomes the concern instead of the reason for Low."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[df["split"] == split]
    if definition != "alignment":
        return [Example(r.text, r.label, f"deciding fact: {r.decisive}", "synthetic") for r in df.itertuples(index=False)]
    out = []
    for r in df.itertuples(index=False):
        theme_note = r.decisive if r.decisive.startswith("theme") else f"theme ({r.theme})"
        reason = theme_note if r.decisive.startswith("theme") else f"{theme_note}; concern: {r.decisive}"
        out.append(Example(r.text, THEME_ALIGNMENT[r.theme], reason, "synthetic"))
    return out


class Retriever:
    """Cosine similarity over mean-pooled MiniLM embeddings (loaded lazily; runs on CPU in seconds)."""

    def __init__(self, examples: list[Example]):
        self.examples = examples
        self._model = None
        self.matrix = self.embed([e.text for e in examples]) if examples else np.zeros((0, 384))

    def embed(self, texts: list[str]) -> np.ndarray:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
            self._model = AutoModel.from_pretrained(EMBED_MODEL).eval()
        vecs = []
        for i in range(0, len(texts), 64):
            batch = self._tok(texts[i : i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                out = self._model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            v = (out * mask).sum(1) / mask.sum(1)
            vecs.append(torch.nn.functional.normalize(v, dim=1).numpy())
        return np.vstack(vecs)

    def top_k(self, text: str, k: int, min_sponsor: int = 0) -> list[Example]:
        """The k most similar examples, never the grant itself (leave-one-out). With min_sponsor, at least that many
        of them are the sponsor's own ratings (the most similar ones), so synthetic grants can't crowd them out."""
        if k <= 0 or not self.examples:
            return []
        sims = self.matrix @ self.embed([text])[0]
        order = [i for i in np.argsort(-sims) if self.examples[i].text.strip() != text.strip()]  # leave-one-out
        chosen = [i for i in order if self.examples[i].source == "sponsor"][:min(min_sponsor, k)]
        chosen += [i for i in order if i not in chosen][: k - len(chosen)]
        return [self.examples[i] for i in sorted(chosen, key=lambda i: -sims[i])]


def judge_prompt(text: str, profile_text: str, examples: list[Example], facts: str = "") -> str:
    parts = [f"Organization profile:\n{profile_text}"]
    if examples:
        shots = "\n\n".join(f"Listing:\n{e.text}\nRating: {e.label} ({e.reason})" for e in examples)
        parts.append(f"Similar grants already rated:\n\n{shots}")
    parts.append(f"Grant listing to rate:\n{text}")
    if facts:
        parts.append("An automatic requirement check of this listing found the following. It can be wrong, "
                     f"so confirm each point against the listing text:\n{facts}")
    return "\n\n".join(parts)


def checklist_facts(row: dict) -> str:
    """One checklist result row (results.csv) as hints for the judge."""
    lines = []
    if row.get("eligibility") == "Not a lead":
        lines.append(f"- Looks ruled out: {row.get('eligibility_why', '')}")
    elif row.get("check"):
        lines.append(f"- Depends on: {row['check']}")
    else:
        lines.append(f"- No hard restriction found ({row.get('eligibility_why', '')})")
    if row.get("theme_areas"):
        lines.append(f"- Funds: {row['theme_areas']}")
    return "\n".join(lines)


def vote(answers: list[dict]) -> tuple[str | None, float, str]:
    """(majority tier, its share of valid answers, the reason of the first answer that gave it)."""
    tiers = [map_fit(a.get("fit")) for a in answers if isinstance(a, dict) and "_error" not in a]
    tiers = [t for t in tiers if t]
    if not tiers:
        return None, 0.0, ""
    counts = Counter(tiers)
    best = max(counts.values())
    # Ties go to the middle tier (Moderate), then to the lower one: the cautious reading of a split vote.
    tied = sorted((t for t in counts if counts[t] == best), key=lambda t: (t != "Moderate", TIERS.index(t)))
    winner = tied[0]
    reason = next(str(a.get("reason", "")) for a in answers
                  if isinstance(a, dict) and map_fit(a.get("fit")) == winner)
    return winner, best / len(tiers), reason


class Judge:
    def __init__(self, backend, cache: AnswerCache, profile_text: str, retriever: Retriever | None, k: int = 4,
                 votes: int = 1, temperature: float = 0.6, thinking: bool = False, definition: str = "lead",
                 min_sponsor: int = 0):
        self.backend, self.cache, self.profile_text = backend, cache, profile_text
        self.retriever, self.k, self.votes, self.thinking = retriever, k, votes, thinking
        self.temperature = temperature if votes > 1 else 0.0
        self.definition, self.min_sponsor = definition, min_sponsor
        self.instructions = ALIGNMENT_INSTRUCTIONS if definition == "alignment" else JUDGE_INSTRUCTIONS

    def requests(self, text: str, facts: str = "") -> list[tuple[str, str, int]]:
        """(cache version, prompt, sample index) for each answer this grant needs."""
        shots = self.retriever.top_k(text, self.k, self.min_sponsor) if self.retriever else []
        profile_text = self.profile_text
        if self.definition == "alignment":  # the lead rules are eligibility: concerns here, not ratings
            profile_text = profile_text.replace(
                "## Lead rules\n", "## Eligibility notes (report a conflict as the concern; it doesn't change fit)\n")
        user = judge_prompt(text, profile_text, shots, facts)
        base = hashlib.sha256((self.instructions + user).encode()).hexdigest()[:12]
        mode = "-think" if self.thinking else ""
        return [(f"{base}-t{self.temperature}-s{i}{mode}", user, i) for i in range(self.votes)]

    def ask(self, version: str, user: str, sample: int) -> dict:
        # Thinking mode reasons step by step before the JSON (parse_json_answer drops the <think> block).
        budget = 2500 if self.thinking else 300 if self.definition == "alignment" else 150  # + a concern sentence
        raw = self.backend.generate(self.instructions, user, max_new_tokens=budget,
                                    temperature=self.temperature, seed=sample if self.temperature else None)
        return parse_json_answer(raw)


def default_pool(profile_name: str, sponsor_csv: Path, sponsor_rows: tuple[int, int] | None,
                 synthetic_csv: Path | None, definition: str = "lead") -> list[Example]:
    pool = []
    if sponsor_rows and Path(sponsor_csv).exists():
        pool += sponsor_examples(sponsor_csv, sponsor_rows, definition)
    if synthetic_csv and Path(synthetic_csv).exists():
        pool += synthetic_examples(synthetic_csv, definition=definition)
    return pool


SPONSOR_CSV = REPO_ROOT / "data" / "real_grants.csv"
SYNTHETIC_ARDOOK_DATA = REPO_ROOT / "data" / "synthetic_ardook_data.csv"
