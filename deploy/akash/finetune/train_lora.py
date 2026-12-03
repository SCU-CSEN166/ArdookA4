"""LoRA fine-tune of Qwen3-32B on the Fit judge's prompts (runs on the rented Akash GPU, not on a laptop).

Input: data/finetune/train.jsonl and valid.jsonl from src/make_finetune_data.py, with a "reason" per row written by
rationalize.py. Each example is the app's exact chat (judge instructions + user prompt, Qwen3 thinking off); the
loss is only on the answer: {"fit": ..., "reason": ...}<|im_end|>.

  python train_lora.py --data /data/finetune --out /data/adapter            # bf16 LoRA if it fits, else 4-bit
  python train_lora.py ... --quant 4bit --max-minutes 70

Saves a PEFT adapter (adapter_model.safetensors + adapter_config.json) that vLLM serves next to the base model
with --enable-lora. Training stops early at --max-minutes and still saves, so a slow GPU can't run past the lease.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

BASE = "Qwen/Qwen3-32B"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def encode(tok, row: dict) -> tuple[list[int], int]:
    """(token ids, number of answer tokens at the end)."""
    prompt = tok.apply_chat_template([{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    answer = json.dumps({"fit": row["fit"], "reason": row["reason"]}, ensure_ascii=False) + "<|im_end|>"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    return p + a, len(a)


def answer_loss(model, ids: list[int], n: int, device) -> torch.Tensor:
    x = torch.tensor([ids], device=device)
    # Only the logits that predict the answer: the full 3k x 152k vocabulary would cost ~2 GB for nothing.
    logits = model(input_ids=x, use_cache=False, logits_to_keep=n + 1).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, x[0, -n:])


@torch.no_grad()
def evaluate(model, data: list[tuple[list[int], int]], device) -> float:
    model.eval()
    losses = [answer_loss(model, ids, n, device).item() for ids, n in data]
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("/data/finetune"))
    parser.add_argument("--out", type=Path, default=Path("/data/adapter"))
    parser.add_argument("--quant", choices=["auto", "bf16", "4bit"], default="auto")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--accum", type=int, default=16, help="examples per optimizer step")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-minutes", type=float, default=75)
    parser.add_argument("--eval-every", type=int, default=30, help="optimizer steps")
    parser.add_argument("--seed", type=int, default=166)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    train = [encode(tok, r) for r in load_rows(args.data / "train.jsonl")]
    valid = [encode(tok, r) for r in load_rows(args.data / "valid.jsonl")]
    log(f"{len(train)} train / {len(valid)} valid examples, {sum(len(i) for i, _ in train) / 1e6:.2f}M train tokens, "
        f"longest {max(len(i) for i, _ in train)}")

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    quant = args.quant if args.quant != "auto" else ("bf16" if gpu_gb > 75 else "4bit")  # 61 GiB of weights + ~6 GiB to train
    log(f"GPU {torch.cuda.get_device_name(0)} {gpu_gb:.0f} GB -> {quant}")
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "device_map": {"": 0}}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(BASE, **kwargs)
    log(f"loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GB on GPU")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()  # from_pretrained returns eval mode, where gradient checkpointing is skipped
    device = torch.device("cuda:0")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    total_steps = max(1, math.ceil(len(train) * args.epochs / args.accum))
    warmup = max(1, int(total_steps * 0.08))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    # Memory check on the longest example first: fail fast (exit 3) so the caller can retry in 4-bit.
    longest = max(train, key=lambda t: len(t[0]))
    try:
        answer_loss(model, *longest, device).backward()
        model.zero_grad(set_to_none=True)
    except torch.cuda.OutOfMemoryError:
        log("out of GPU memory on the longest example")
        sys.exit(3)
    log(f"peak memory on the longest example: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    v0 = evaluate(model, valid, device)
    log(f"valid loss before training: {v0:.4f}")
    history = {"quant": quant, "valid_loss": [(0, v0)], "train_loss": []}

    model.train()
    order = []
    while len(order) < total_steps * args.accum:
        epoch = list(range(len(train)))
        random.shuffle(epoch)
        order += epoch
    order = order[: total_steps * args.accum]
    start, step, running, tokens = time.time(), 0, [], 0
    stopped_early = False
    for i, idx in enumerate(order):
        ids, n = train[idx]
        loss = answer_loss(model, ids, n, device)
        (loss / args.accum).backward()
        running.append(loss.item())
        tokens += len(ids)
        if (i + 1) % args.accum:
            continue
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        elapsed = time.time() - start
        mean = sum(running) / len(running)
        history["train_loss"].append((step, mean))
        log(f"step {step}/{total_steps} loss {mean:.4f} lr {lr_at(step - 1):.2e} "
            f"{tokens / elapsed:.0f} tok/s, eta {elapsed / step * (total_steps - step) / 60:.0f} min")
        running = []
        if step % args.eval_every == 0 or step == total_steps:
            v = evaluate(model, valid, device)
            history["valid_loss"].append((step, v))
            log(f"valid loss {v:.4f}")
            model.save_pretrained(args.out)  # a usable adapter even if the lease ends early
        if elapsed / 60 > args.max_minutes:
            log(f"time budget of {args.max_minutes} min reached at step {step}; stopping")
            stopped_early = True
            break

    if not history["valid_loss"] or history["valid_loss"][-1][0] != step:
        history["valid_loss"].append((step, evaluate(model, valid, device)))
    history.update(steps=step, total_steps=total_steps, stopped_early=stopped_early, minutes=(time.time() - start) / 60,
                   args={k: str(v) for k, v in vars(args).items()})
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    (args.out / "training_history.json").write_text(json.dumps(history, indent=1))
    log(f"saved adapter to {args.out} ({sum(f.stat().st_size for f in args.out.iterdir()) / 2**20:.0f} MB); "
        f"valid loss {history['valid_loss'][0][1]:.4f} -> {history['valid_loss'][-1][1]:.4f}")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
