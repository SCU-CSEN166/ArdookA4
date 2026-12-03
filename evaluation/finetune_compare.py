"""Fine-tuned Qwen3-32B (LoRA, deploy/akash/finetune/) vs the base model, as the app's Fit judge (k=16, lead).

Both models are scored on the sets the fine-tune never saw: synthetic Ardook Data test split (in-distribution),
the alternative-generator Ardook Data set (held-out style), the sponsor's rated rows (real grants) for each
profile, Giap's Ardook synthetic test split, and the TA's hidden test (lead = checklist doesn't rule it out and
Fit isn't Low; the checklist answers are the base model's, since only the judge was fine-tuned).

  python evaluation/finetune_compare.py run --base-url http://<box>/v1      # ask both models (one vLLM server)
  python evaluation/finetune_compare.py score                                # tables from the saved runs

Runs go to outputs/finetune/<model>/<set>/ and the answer caches to outputs/finetune/cache_<model>.json. The base
cache starts as a copy of outputs/cache/judge__qwen-qwen3-32b.json, so answers from the evaluated system's runs
are reused, not asked again.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "finetune"
# finetuned = round 1 (synthetic only); finetuned_r2 = round 2 (odd-numbered real rows + less synthetic,
# src/make_finetune_data_real.py), so its real-grant scores count only the even rows ("<set> even").
# finetuned_half = round 1's update at half strength (deploy/akash/finetune/scale_adapter.py 0.5).
MODELS = {"base": "Qwen/Qwen3-32B", "finetuned": "ardook-ft", "finetuned_r2": "ardook-ft2", "finetuned_half": "ardook-ft-half",
          "finetuned_r3": "ardook-ft3"}  # round 3: all real rows, so only the non-real sets are fair for it
REAL_SETS = ("ad_real", "ardook_real")
SETS = {  # name: (profile, run_judge.py arguments)
    "ad_synthetic_test": ("ardook-data", ["--input", "data/synthetic_ardook_data.csv", "--split", "test"]),
    "ad_alt_heldout": ("ardook-data", ["--input", "data/synthetic_ardook_data_alt.csv", "--split", "test"]),
    "ad_real": ("ardook-data", ["--input", "data/real_grants.csv", "--labeled-only"]),
    "ad_hidden": ("ardook-data", ["--input", "hiddenTest/Ardook_hidden_test_grants.xlsx"]),
    # The app's Ardook pool is the sponsor's rows 38+ only (app/api/screening.py), not the Ardook Data synthetic pool.
    "ardook_real": ("ardook", ["--input", "data/real_grants.csv", "--labeled-only", "--pool", "sponsor"]),
    "ardook_synthetic_test": ("ardook", ["--input", "data/synthetic_grants.csv", "--split", "test", "--pool", "sponsor"]),
}
HIDDEN_CHECKLIST = REPO / "outputs" / "compare" / "hidden-checklist-qwen" / "results.csv"
HIDDEN_LABELS = REPO / "hiddenTest" / "ardook_hidden_test_labels.xlsx"


def run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base_cache = OUT / "cache_base.json"
    if not base_cache.exists() and (REPO / "outputs/cache/judge__qwen-qwen3-32b.json").exists():
        shutil.copy(REPO / "outputs/cache/judge__qwen-qwen3-32b.json", base_cache)
    for model in args.models:
        for name, (profile, set_args) in SETS.items():
            if args.sets and name not in args.sets:
                continue
            cmd = [sys.executable, "src/run_judge.py", *set_args, "--profile", profile, "--k", "16",
                   "--model", MODELS[model], "--base-url", args.base_url, "--api-key-env", args.api_key_env,
                   "--workers", str(args.workers), "--cache", str(OUT / f"cache_{model}.json"),
                   "--out", str(OUT / model / name)]
            print(f"== {model} / {name}", flush=True)
            subprocess.run(cmd, cwd=REPO, check=True)


def read(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}


def macro_f1(pairs) -> float:
    f1s = []
    for t in ("Low", "Moderate", "High"):
        tp = sum(g == t and p == t for g, p in pairs)
        fp = sum(g != t and p == t for g, p in pairs)
        fn = sum(g == t and p != t for g, p in pairs)
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else float("nan")


def score(args) -> None:
    rows = []
    names = [n for n in SETS for n in ([n, f"{n} even"] if n in REAL_SETS else [n])]
    for name in names:
        line = {"set": name}
        for model in MODELS:
            path = OUT / model / name.removesuffix(" even") / "results.csv"
            if not path.exists():
                continue
            res = read(path)
            if name.endswith(" even"):  # the real rows round 2 didn't train on
                res = {i: r for i, r in res.items() if int(i) % 2 == 0}
            elif name in REAL_SETS and model == "finetuned_r2":
                continue  # trained on the odd rows: only the even-row line is a fair score
            if name == "ad_hidden":
                check = read(HIDDEN_CHECKLIST)
                gold = {str(k): v.strip().lower() == "good"
                        for k, v in pd.read_excel(HIDDEN_LABELS, dtype=str)[["grant_id", "label"]].values}
                lead = [(gold[i], check[i]["eligibility"] != "Not a lead" and r["fit"] != "Low")
                        for i, r in res.items() if i in gold and i in check]
                line[f"{model} lead acc"] = sum(a == b for a, b in lead) / len(lead)
                line["n"] = len(lead)
                continue
            pairs = [(r["gold_fit"], r["fit"]) for r in res.values() if r["gold_fit"]]
            line["n"] = len(pairs)
            line[f"{model} acc"] = sum(g == p for g, p in pairs) / len(pairs)
            line[f"{model} F1"] = macro_f1(pairs)
            line[f"{model} relevant acc"] = sum((g != "Low") == (p != "Low") for g, p in pairs) / len(pairs)
            line[f"{model} predicted"] = dict(Counter(p for _, p in pairs))
        rows.append(line)
    df = pd.DataFrame(rows).set_index("set")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df.drop(columns=[c for c in df.columns if "predicted" in c]))
        print()
        print(df[[c for c in df.columns if "predicted" in c]].to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "comparison.csv")
    print(f"\nWrote {(OUT / 'comparison.csv').relative_to(REPO)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default="AKASH_LLM_KEY")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--sets", nargs="+", choices=list(SETS))
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(fn=run)
    sub.add_parser("score").set_defaults(fn=score)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
