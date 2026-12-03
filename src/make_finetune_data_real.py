"""Round 2 of the Qwen3-32B fine-tune: train mostly on the sponsor's real rated grants, not on synthetic templates.

Round 1 (src/make_finetune_data.py, synthetic only) learned the synthetic generator: 0.93 -> 0.99 on its own test
split, but worse on the alternative generator's grants (0.765 -> 0.695) and on real grants (0.500 -> 0.464).
Round 2 trains on the real sponsor-rated grants of one half of the sheet and keeps the other half for scoring:

  train   sponsor-rated rows with an ODD row number (both profiles: rows 1-37 Ardook Data, 38+ Ardook), repeated
          --real-repeat times, plus a smaller sample of round 1's synthetic rows (their reasons already written)
  score   rows with an EVEN row number, the alt-generator set and the TA's hidden test (evaluation/finetune_compare.py)

Prompts are the app's exactly (lead judge, k=16, a grant never its own example). The target reason for a real row is
written by rationalize.py from the sponsor's own notes ("Why It Fits", "Key Concern").

  python src/make_finetune_data_real.py --round1 data/finetune/round1 --out data/finetune/round2
"""

import argparse
import json
import random
from pathlib import Path

from ardook_grants.data import load_any
from ardook_grants.judge import (JUDGE_INSTRUCTIONS, SPONSOR_CSV, SYNTHETIC_ARDOOK_DATA, Judge, Retriever,
                                 judge_profile_text, sponsor_examples, synthetic_examples)
from ardook_grants.profile import ARDOOK_DATA_PROFILE, PROFILE_PATH, REPO_ROOT, load_profile

K = 16


def real_rows(profile: str, path: Path, pool, label_rows, parity: int) -> list[dict]:
    notes = {e.text.strip(): e.reason for e in sponsor_examples(SPONSOR_CSV, label_rows)}
    judge = Judge(None, None, judge_profile_text(path), Retriever(pool), k=K)
    rows = []
    for g in load_any(SPONSOR_CSV, label_rows=label_rows):
        if not g.get("gold_fit") or (parity is not None and g["id"] % 2 != parity):
            continue
        (_, user, _), = judge.requests(g["text"])
        note = notes.get(g["text"].strip(), "")
        rows.append({"profile": profile, "system": JUDGE_INSTRUCTIONS, "user": user, "fit": g["gold_fit"],
                     "hint": f"the staff's own notes on it: {note}" if note else "the staff rated it so",
                     "text": g["text"], "source": "real", "row": g["id"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round1", type=Path, default=REPO_ROOT / "data" / "finetune" / "round1")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "finetune" / "round2")
    parser.add_argument("--real-repeat", type=int, default=3)
    parser.add_argument("--synthetic", type=int, default=420, help="round 1 synthetic rows to keep")
    parser.add_argument("--rows", choices=["odd", "all"], default="odd",
                        help="odd: round 2 (even rows held out for scoring); all: round 3, every rated real row")
    parser.add_argument("--seed", type=int, default=167)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    ad_rows = load_profile(ARDOOK_DATA_PROFILE)["labeled_sheet_rows"]
    ad_pool = sponsor_examples(SPONSOR_CSV, (ad_rows[0], ad_rows[1])) + synthetic_examples(SYNTHETIC_ARDOOK_DATA)
    ar_rows = load_profile(PROFILE_PATH).get("labeled_sheet_rows") or [38, None]
    ar_pool = sponsor_examples(SPONSOR_CSV, (ar_rows[0], ar_rows[1] or 10**6))
    parity = 1 if args.rows == "odd" else None
    real = (real_rows("ardook-data", ARDOOK_DATA_PROFILE, ad_pool, (ad_rows[0], ad_rows[1]), parity)
            + real_rows("ardook", PROFILE_PATH, ar_pool, (ar_rows[0], ar_rows[1] or 10**6), parity))

    synth = [json.loads(line) for line in (args.round1 / "train.jsonl").open(encoding="utf-8")]
    synth = rng.sample(synth, min(args.synthetic, len(synth)))
    for r in synth:
        r["source"] = "synthetic"
    valid = [json.loads(line) for line in (args.round1 / "valid.jsonl").open(encoding="utf-8")][:40]

    train = real * args.real_repeat + synth
    rng.shuffle(train)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "real.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in real), encoding="utf-8")
    (args.out / "synthetic.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in synth), encoding="utf-8")
    (args.out / "valid.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in valid), encoding="utf-8")
    mix = {}
    for r in real:
        mix[(r["profile"], r["fit"])] = mix.get((r["profile"], r["fit"]), 0) + 1
    print(f"real training rows ({args.rows}): {len(real)} {mix}; synthetic {len(synth)}; "
          f"train after x{args.real_repeat}: {len(train)}; valid {len(valid)}")


if __name__ == "__main__":
    main()
