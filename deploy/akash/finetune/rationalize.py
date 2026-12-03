"""Write the target reason for each training row with the base model (runs on the GPU box, before training).

The base Qwen3-32B (vLLM on localhost) gets the app's exact judge prompt plus the known rating and its deciding
fact, and writes the answer JSON. The rating is forced to the known one; only its one-sentence reason is kept, so
the fine-tuned model learns the staff's ratings while keeping the base model's style of reason. If the answer is
unusable, the deciding fact itself becomes the reason.

  python rationalize.py --data /data/finetune --url http://127.0.0.1:8001/v1
Adds "reason" to every row of train.jsonl and valid.jsonl in place.
"""

import argparse
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GUIDE = """

Staff already rated this grant {fit}. The deciding fact: {hint}.
Answer with exactly that rating. The reason is one short sentence naming the deciding fact as this listing states it
(quote the program's focus or the requirement); don't mention staff or this note."""


def ask(url: str, row: dict) -> str:
    body = {"model": "Qwen/Qwen3-32B", "temperature": 0, "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": row["system"]},
                         {"role": "user", "content": row["user"] + GUIDE.format(fit=row["fit"], hint=row["hint"])}]}
    req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '-')}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        content = json.loads(r.read())["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", content, re.S)
    try:
        answer = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        answer = {}
    reason = str(answer.get("reason", "")).strip()
    if answer.get("fit") != row["fit"] or not reason or len(reason) > 300 or re.search(r"\bstaff\b", reason, re.I):
        return ""
    return reason


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("/data/finetune"))
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--files", nargs="+", default=["valid.jsonl", "train.jsonl"])
    args = parser.parse_args()
    for name in args.files:
        path = args.data / name
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        with ThreadPoolExecutor(args.workers) as ex:
            reasons = list(ex.map(lambda r: ask(args.url, r), rows))
        fallback = 0
        for row, reason in zip(rows, reasons):
            if not reason:
                fallback += 1
                reason = row["hint"][0].upper() + row["hint"][1:] + "."
            row["reason"] = reason
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} rows, {fallback} fell back to the deciding fact", flush=True)
        for r in rows[:3]:
            print(f"  {r['fit']}: {r['reason']}")


if __name__ == "__main__":
    main()
