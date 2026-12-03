# Fine-tuning Qwen3-32B for the Fit judge (LoRA, on a rented Akash GPU)

This is real fine-tuning: it trains new weights (a LoRA adapter, 134M parameters across every attention and MLP
projection of Qwen3-32B). The prompt stays the same. The model learns to rate grants the way the labels do, using
the **exact prompt the web app sends**: the judge's lead definition, the 16 most similar already-rated grants as
examples, and Qwen3's thinking turned off.

## Data (`src/make_finetune_data.py`)

| | Grants | Labels | Retrieval pool in the prompt (as in the app) |
| --- | --- | --- | --- |
| Ardook Data | 900 from `data/synthetic_ardook_data_train.csv` | the generator's label, fixed by the deciding fact | sponsor rows 1–37 + synthetic pool split |
| Ardook | 600 from `data/synthetic_grants.csv` (train split) | Giap's rule: anything bad → Low, all good → High, else Moderate | sponsor rows 38+ |

- Rows that are open only to US-registered organizations (148) are dropped from the Ardook set. Giap's
  generator rates them a good location, but the Ardook profile's lead rules say US-only grants aren't leads.
- Each target is `{"fit": <label>, "reason": <one sentence>}`. The base model writes the reason on the GPU before
  training (`rationalize.py`): it is told the known rating and the deciding fact. If its answer is unusable, the
  deciding fact itself becomes the reason.
- 1,440 train / 60 validation rows. Prompts are about 3,000 tokens each.
- **Never in training:** the synthetic Ardook Data test split, the alt-generator set, Giap's test split, every
  sponsor-rated real row, and the TA's hidden test. Those are the comparison sets (`evaluation/finetune_compare.py`).

## Training (`train_lora.py`)

bf16 LoRA (r=16, alpha=32, dropout 0.05) on all linear projections. Loss is on the answer tokens only.
AdamW at lr 1.5e-4 with warmup and cosine decay, 16 grants per step, gradient checkpointing. On an RTX PRO 6000
(96 GB) it peaks at 66 GB and runs at about 640 tokens/s, so 2/3 of an epoch (61 steps) takes about 76 minutes.
Training stops at `--max-minutes` and still saves, so it can't outlive the lease. On GPUs under 75 GB it switches
to 4-bit QLoRA.

## Steps

```bash
python src/make_finetune_data.py --ardook-data 900 --ardook 600          # data/finetune/*.jsonl
A="python deploy/akash/akash_llm.py --sdl deploy/akash/finetune/qwen3-32b-finetune.yaml --state finetune"
$A up --name ardook-qwen3-32b-finetune && $A lease [--provider ...]      # boot downloads the weights (~2 min)
$A shell 'pip install peft'
$A push data/finetune/train.jsonl /data/finetune/train.jsonl             # same for valid.jsonl and the 3 scripts
$A shell 'nohup env -u VLLM_API_KEY vllm serve Qwen/Qwen3-32B --port 8001 --max-model-len 8192 > /data/vllm_base.log 2>&1 &'
$A shell 'cd /data && python3 rationalize.py'                            # ~10 min; then stop that vLLM
$A shell 'cd /data && nohup python3 train_lora.py --epochs 0.67 --max-minutes 82 > /data/train.log 2>&1 &'
$A shell 'python3 /data/to_bf16.py /data/adapter /data/adapter_bf16'
$A shell 'nohup vllm serve Qwen/Qwen3-32B --port 8000 --max-model-len 8192 --enable-lora --max-lora-rank 16 \
    --lora-modules ardook-ft=/data/adapter_bf16 > /data/vllm_ft.log 2>&1 &'  # base and fine-tuned on one server
python evaluation/finetune_compare.py run --base-url http://<url from `$A status`>/v1
python evaluation/finetune_compare.py score
$A pull /data/adapter_bf16/adapter_model.safetensors outputs/finetune/adapter/adapter_model.safetensors
$A down
```

`shell`, `push` and `pull` go through the provider's lease shell (Console API JWT). No extra port is opened.
`pkill -f` patterns must not match the shell's own command line (use `[v]llm serve`), or they kill the shell.

## Using the adapter

vLLM serves it next to the base model: `--enable-lora --max-lora-rank 16 --lora-modules ardook-ft=<dir>`, and
requests that ask for model `ardook-ft` use it. In the app, set the model name to `ardook-ft` on the Settings page.
The adapter must be in the container first (bake it into an image, or download it at boot from wherever it's kept).

## Results (2026-11-30, one RTX PRO 6000 lease)

Fit accuracy as the app's judge (lead definition, k=16), on grants each model never trained on. Base and the
fine-tunes were run on the same vLLM server (`evaluation/finetune_compare.py score`, `outputs/finetune/comparison.csv`).

| Set | n | Base | Round 1 | Round 2 | Round 3 | Round 1 at half strength |
| --- | --- | --- | --- | --- | --- | --- |
| Synthetic Ardook Data test (round 1's generator) | 250 | 0.932 | **0.992** | 0.920 | | |
| Alt-generator Ardook Data (held-out style) | 200 | 0.765 | 0.695 | 0.830 | **0.865** | 0.770 |
| Real Ardook Data, even rows | 12 | 0.667 | 0.583 | **0.750** | (trained on) | 0.667 |
| Real Ardook, even rows | 42 | 0.500 | 0.524 | 0.500 | (trained on) | 0.500 |
| Giap's Ardook synthetic test (round 1's generator) | 300 | 0.543 | **0.750** | 0.643 | | |
| TA hidden test, lead accuracy | 10 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

- **Round 1** (1,440 synthetic rows, 61 steps) learned the synthetic generators, not the task. It got near-perfect
  on their own test splits but worse on the other generator's grants (it stopped calling Highs High: recall
  0.63 → 0.29) and no better on real grants.
- **Round 2** (`src/make_finetune_data_real.py`: the 57 odd-numbered sponsor-rated real grants ×4 + 380 synthetic,
  38 steps, lr 1e-4) is the first fine-tune that beats base on data it never saw. +6.5 points on the
  alt-generator set; on the 54 held-out real grants 0.556 vs 0.537, which is one grant and within noise.
- **Round 3** (all 111 real rated grants ×2 + 260 synthetic, 30 steps) is the production candidate: same recipe,
  every real label. On the alt-generator set it scores 0.865 (F1 0.858), the best of all. No real grant is left
  to score it on, so round 2's real-grant numbers are its estimate. Adapter: `outputs/finetune/adapter_round3/`.
- The real-grant sets are small. A difference of one or two grants isn't evidence either way.
