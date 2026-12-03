"""Build the fine-tuning set for Qwen3-32B: the exact Fit-judge prompts the web app sends, with known ratings.

Each row is one grant rated with the app's final judge prompt (judge.py's lead definition, the 16 most similar
already-rated grants as examples, Qwen3 thinking off). The target is the grant's known rating plus a one-sentence
reason. Reasons are written on the GPU before training by the base model, told the known rating and its deciding
fact (deploy/akash/finetune/train_lora.py --rationalize), so the fine-tuned model keeps Qwen3's own voice.

Training data (never the evaluation sets):
  Ardook Data   data/synthetic_ardook_data_train.csv (all 1,500; both of its splits are training data)
  Ardook        data/synthetic_grants.csv split=train (Giap's generator), without the rows open only to
                organizations registered in the United States: that generator counts them as a good location, but
                the Ardook profile's lead rules say US-only grants are not leads
Retrieval pools are the app's (app/api/screening.py): Ardook Data = sponsor rows 1-37 + the synthetic pool split
of data/synthetic_ardook_data.csv; Ardook = sponsor rows 38+. A grant is never its own example.

Held out for evaluation: data/synthetic_ardook_data.csv test split, data/synthetic_ardook_data_alt.csv,
data/synthetic_grants.csv test split, every sponsor-rated row of data/real_grants.csv, and the TA's hidden test.

Usage (from the repo root):
  python src/make_finetune_data.py --ardook-data 900 --ardook 600
Writes data/finetune/train.jsonl and valid.jsonl (data/ is git-ignored).
"""

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

from ardook_grants.data import load_synthetic, load_synthetic_facts
from ardook_grants.judge import (JUDGE_INSTRUCTIONS, SPONSOR_CSV, SYNTHETIC_ARDOOK_DATA, Judge, Retriever,
                                 judge_profile_text, sponsor_examples, synthetic_examples)
from ardook_grants.profile import ARDOOK_DATA_PROFILE, PROFILE_PATH, REPO_ROOT, load_profile

K = 16  # app/api/config.py JUDGE_K
US_ONLY = re.compile(r"registered in the United States", re.I)


def ardook_data_hint(decisive: str) -> str:
    kind, _, fact = decisive.partition(":")
    fact = fact.strip()
    return {
        "theme (core)": f"it funds {fact}, which is core to the mission, and nothing stated rules the organization out",
        "theme (adjacent)": f"it funds {fact}, which is related to the mission but not core",
        "theme (off)": f"it funds {fact}, which is off-mission",
        "applicant": f"only certain applicants may apply ({fact}), which rules the organization out",
        "geo": f"a location requirement ({fact}) rules the organization out",
        "stage": f"a size or revenue requirement ({fact}) that a new venture can't meet",
    }.get(kind.strip(), decisive)


def ardook_hint(theme: str, geo: str, entity: str) -> str:
    """Giap's generator: Low if anything is bad, High if all good, else Moderate."""
    parts = []
    if theme == "bad":
        parts.append("what it funds is off-mission for Ardook")
    if geo == "bad":
        parts.append("it is limited to a country where Ardook doesn't work")
    if entity == "bad":
        parts.append("an applicant requirement in the listing rules Ardook out")
    if parts:
        return "; ".join(parts)
    if theme == "partial":
        parts.append("what it funds is related to Ardook's mission but not core")
    if geo == "partial":
        parts.append("it is limited to Georgia, so it is a lead only once Ardook has launched in Tbilisi")
    if entity == "partial":
        parts.append("it depends on a fact the profile leaves unknown (e.g. legal form, revenue or company age)")
    if parts:
        return "; ".join(parts)
    return "what it funds is at the core of Ardook's mission and nothing stated rules Ardook out"


def build(profile_path: Path, pool, grants: list[dict], profile: str) -> list[dict]:
    retriever = Retriever(pool)
    judge = Judge(None, None, judge_profile_text(profile_path), retriever, k=K)
    rows = []
    for g in grants:
        (_, user, _), = judge.requests(g["text"])  # exactly the app's prompt (votes=1, no checklist hints)
        rows.append({"profile": profile, "system": JUDGE_INSTRUCTIONS, "user": user, "fit": g["gold_fit"],
                     "hint": g["hint"], "text": g["text"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ardook-data", type=int, default=900, help="Ardook Data grants to sample (max 1,500)")
    parser.add_argument("--ardook", type=int, default=600, help="Ardook grants to sample")
    parser.add_argument("--valid", type=int, default=60)
    parser.add_argument("--seed", type=int, default=166)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "finetune")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    # Ardook Data
    ad = load_synthetic_facts(REPO_ROOT / "data" / "synthetic_ardook_data_train.csv")
    for g in ad:
        g["hint"] = ardook_data_hint(g["decisive"])
    ad = rng.sample(ad, min(args.ardook_data, len(ad)))
    rows_ad = load_profile(ARDOOK_DATA_PROFILE)["labeled_sheet_rows"]
    pool_ad = sponsor_examples(SPONSOR_CSV, (rows_ad[0], rows_ad[1])) + synthetic_examples(SYNTHETIC_ARDOOK_DATA)
    out = build(ARDOOK_DATA_PROFILE, pool_ad, ad, "ardook-data")

    # Ardook (Giap's generator)
    df = pd.read_csv(REPO_ROOT / "data" / "synthetic_grants.csv")
    df = df[df["split"] == "train"].reset_index(drop=True)
    ar = load_synthetic(REPO_ROOT / "data" / "synthetic_grants.csv", "train")
    for g, r in zip(ar, df.itertuples(index=False)):
        g["hint"], g["us_only"] = ardook_hint(r.theme, r.geo, r.entity), bool(US_ONLY.search(r.text))
    dropped = sum(g["us_only"] for g in ar)
    ar = [g for g in ar if not g["us_only"]]
    # The generator makes all-good grants (High) a third of the set; keep its label mix but cap High at 40%.
    by = {t: [g for g in ar if g["gold_fit"] == t] for t in ("High", "Moderate", "Low")}
    n_high = min(len(by["High"]), int(args.ardook * 0.4))
    rest = rng.sample(by["Moderate"] + by["Low"], args.ardook - n_high)
    ar = rng.sample(by["High"], n_high) + rest
    rows_ar = load_profile(PROFILE_PATH).get("labeled_sheet_rows") or [38, None]
    pool_ar = sponsor_examples(SPONSOR_CSV, (rows_ar[0], rows_ar[1] or 10**6))
    out += build(PROFILE_PATH, pool_ar, ar, "ardook")

    rng.shuffle(out)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("valid.jsonl", out[: args.valid]), ("train.jsonl", out[args.valid:])):
        with (args.out / name).open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    mix = pd.DataFrame(out).groupby(["profile", "fit"]).size().to_dict()
    print(f"{len(out)} rows ({len(out) - args.valid} train / {args.valid} valid); dropped {dropped} US-only Ardook rows; "
          f"pools: Ardook Data {len(pool_ad)}, Ardook {len(pool_ar)}; mix {mix}")


if __name__ == "__main__":
    main()
