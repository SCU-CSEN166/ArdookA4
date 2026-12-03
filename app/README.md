# Ardook Grant Screener (web app)

The product version of our system, for Ardook staff: upload a list of grants (CSV or Excel), and each grant is
rated High / Moderate / Low fit, with eligibility, the reason, and anything to confirm before applying.

Live: https://ardook-grant-screener.vercel.app (one shared login; ask Yash for it).

## How it works

```
Browser (React)  ──/api──▶  API (FastAPI, Python)  ──▶  Qwen3-32B on our Akash GPU (vLLM, OpenAI-compatible)
                                 │
                                 └──▶  Postgres (Neon): batches, results, staff ratings, cached answers
```

The API runs the project's **final evaluated system**, unchanged (`src/ardook_grants`):

1. **Eligibility checklist:** Qwen3-32B answers five question groups; `rules.py` decides Lead / Conditional lead /
   Not a lead from confirmed facts only.
2. **Fit judge:** Qwen3-32B rates the grant with the 16 most similar already-rated grants as examples.
3. **Final Fit** = Low if the checklist rules the grant out, otherwise the judge's Fit.

Differences from the research scripts, none of which change a rating:

- Retrieval embeds with MiniLM on **ONNX Runtime** instead of PyTorch (`app/api/embed.py`). Same model and pooling:
  embeddings match to 2e-7, and the top-16 example lists are identical on all 100 test grants checked.
- Model answers are cached in the database. The answers from our evaluation runs ship with the app
  (`reproduce/bundle/cache/`), so those grants are rated without the GPU. Replaying the 28 labeled real grants gives
  the evaluated scores exactly (3-tier accuracy 0.429, relevant accuracy 0.75).
- **Staff ratings teach it:** when staff change a grant's rating, it is shown instead of the model's and joins that
  profile's example pool, so similar grants screened later see it.

Profiles: **Ardook Data** (examples: sponsor-rated rows 1–37 plus the synthetic pool) and **Ardook** (Timothy's
rows 38+). Each batch is screened for one of them.

## Using the GPU

New grants need the model server. Start it, then paste its address and key on the Settings page:

```bash
python deploy/akash/akash_llm.py up      # then: lease
python deploy/akash/akash_llm.py wait    # prints the URL; the key is AKASH_LLM_KEY in .env
python deploy/akash/akash_llm.py down    # when finished
```

While it is off, the app still replays known grants and keeps new ones waiting; opening the batch again after the
server is up screens them.

## Run locally

```bash
createdb ardook_screener                        # any Postgres
cd app/api && python -m venv .venv && .venv/bin/pip install -r requirements.txt
DATABASE_URL=postgresql:///ardook_screener APP_USERNAME=me APP_PASSWORD=pw SESSION_SECRET=dev \
  .venv/bin/uvicorn main:app --reload --port 8000
cd app/web && npm install && npm run dev        # http://localhost:5173 (proxies /api to :8000)
```

## Deploy (Vercel)

`vercel.json` defines two services: `web` (Vite build of `app/web`) and `api` (a container built from
`app/api/Dockerfile.vercel`, with the MiniLM model baked in). `.vercelignore` uploads only what the app needs.

```bash
vercel deploy --prod
```

Environment variables (Vercel project settings, never in git): `DATABASE_URL` (Neon), `APP_USERNAME`,
`APP_PASSWORD`, `SESSION_SECRET`. Optional: `MODEL_URL`, `MODEL_KEY`, `MODEL_NAME` as defaults for the Settings page.
Changing `APP_PASSWORD` signs everyone out.

## Files

| Path | What |
| --- | --- |
| `api/main.py` | routes: login, upload, batches, screening queue, staff ratings, export, settings |
| `api/screening.py` | runs the final system on one grant; example pools; answer cache; model-server check |
| `api/ingest.py` | reads CSV / Excel uploads; matches columns by name; keeps staff judgments out of the model input |
| `api/embed.py` | MiniLM embeddings on ONNX Runtime |
| `api/export.py` | Excel / CSV export, best fit first |
| `web/src/pages/` | Login, Screenings (history), New screening, Batch (results), Settings |
| `../tests/test_webapp.py` | upload parsing, login tokens, export |
