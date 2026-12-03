"""Screen one grant with the project's final system, exactly as evaluated:

  1. eligibility checklist   Qwen3-32B answers five question groups; the rules in ardook_grants.rules decide
                             Lead / Conditional lead / Not a lead from confirmed facts only
  2. Fit judge               Qwen3-32B rates High / Moderate / Low with the 16 most similar already-rated grants
                             as examples (retrieval-augmented)
  3. final Fit               Low if the checklist rules the grant out, otherwise the judge's Fit

Model answers are cached (the bundled answers from our runs, then the database), so a grant screened before
costs nothing and needs no model server.
"""

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import config  # noqa: F401  (puts src/ on the import path first)
import embed
import numpy as np
from config import BUNDLED_CACHES, JUDGE_K, SPONSOR_CSV, SYNTHETIC_CSV
from psycopg.types.json import Jsonb

from ardook_grants.backends import AnswerCache, APIBackend, APIError, provider_of
from ardook_grants.checklist import build_groups
from ardook_grants.data import map_fit
from ardook_grants.judge import (
    Example,
    Judge,
    judge_profile_text,
    sponsor_examples,
    synthetic_examples,
)
from ardook_grants.pipeline import GROUP_ORDER, OPTIONAL_GROUPS, process
from ardook_grants.profile import ARDOOK_DATA_PROFILE, PROFILE_PATH, load_profile

PROFILES = {
    "ardook-data": {"label": "Ardook Data", "path": ARDOOK_DATA_PROFILE,
                    "blurb": "Woman-led, early-stage AI/data startup (for-profit, US-based)"},
    "ardook": {"label": "Ardook", "path": PROFILE_PATH,
               "blurb": "Laundry social enterprise in Yerevan, Armenia, expanding to Tbilisi, Georgia"},
}


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:24]


# ---------------------------------------------------------------- profiles and example pools

@dataclass
class Profile:
    name: str
    facts: dict
    groups: dict
    judge_text: str
    base_examples: list[Example]


_profiles: dict[str, Profile] = {}


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}")
    if name not in _profiles:
        path = PROFILES[name]["path"]
        facts = load_profile(path)
        rows = facts.get("labeled_sheet_rows") or [38, None]
        examples = sponsor_examples(SPONSOR_CSV, (rows[0], rows[1] or 10**6))
        if name == "ardook-data":  # the synthetic pool was generated for Ardook Data's rules
            examples += synthetic_examples(SYNTHETIC_CSV)
        _profiles[name] = Profile(name, facts, build_groups(facts), judge_profile_text(path), examples)
    return _profiles[name]


class Retriever:
    """Same interface and leave-one-out behavior as ardook_grants.judge.Retriever, with ONNX embeddings."""

    def __init__(self, examples: list[Example], matrix: np.ndarray):
        self.examples, self.matrix = examples, matrix

    def top_k(self, text: str, k: int) -> list[Example]:
        if k <= 0 or not self.examples:
            return []
        sims = self.matrix @ embed.embed([text])[0]
        order = [i for i in np.argsort(-sims, kind="stable") if self.examples[i].text.strip() != text.strip()]
        return [self.examples[i] for i in order[:k]]


_vectors: dict[str, np.ndarray] = {}  # text hash -> embedding, shared by every profile in this process
_vectors_lock = threading.Lock()


def vectors_for(conn, texts: list[str]) -> np.ndarray:
    hashes = [text_hash(t) for t in texts]
    missing = [h for h in dict.fromkeys(hashes) if h not in _vectors]
    if missing:
        rows = conn.execute("SELECT text_hash, vector FROM embeddings WHERE text_hash = ANY(%s)", (missing,)).fetchall()
        with _vectors_lock:
            for r in rows:
                _vectors[r["text_hash"]] = np.frombuffer(r["vector"], dtype=np.float32)
    todo = {h: t for h, t in zip(hashes, texts) if h not in _vectors}
    if todo:
        new = embed.embed(list(todo.values()))
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO embeddings (text_hash, vector) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                            [(h, v.tobytes()) for h, v in zip(todo, new)])
        with _vectors_lock:
            _vectors.update(zip(todo, new))
    return np.vstack([_vectors[h] for h in hashes]) if hashes else np.zeros((0, 384), dtype=np.float32)


def example_pool(conn, profile: Profile) -> list[Example]:
    """The profile's rated examples plus staff corrections (a correction replaces an example with the same text)."""
    rows = conn.execute("SELECT program, text, fit, note FROM corrections WHERE profile = %s ORDER BY id",
                        (profile.name,)).fetchall()
    corrected = {r["text"].strip(): Example(r["text"], r["fit"], f"staff correction: {r['note']}" if r["note"]
                                            else "staff correction", "staff") for r in rows}
    pool = [e for e in profile.base_examples if e.text.strip() not in corrected]
    return pool + list(corrected.values())


def retriever_for(conn, profile: Profile) -> Retriever:
    pool = example_pool(conn, profile)
    return Retriever(pool, vectors_for(conn, [e.text for e in pool]))


# ---------------------------------------------------------------- answer cache

_bundled: dict | None = None


def bundled_answers() -> dict:
    global _bundled
    if _bundled is None:
        _bundled = {}
        for path in BUNDLED_CACHES:
            if Path(path).exists():
                _bundled.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return _bundled


def cached(conn, key: str) -> dict | None:
    hit = bundled_answers().get(key)
    if hit is not None:
        return hit["answer"]
    row = conn.execute("SELECT answer FROM answer_cache WHERE key = %s", (key,)).fetchone()
    return row["answer"] if row else None


def store(conn, key: str, answer: dict, seconds: float) -> None:
    if isinstance(answer, dict) and "_error" in answer:
        return  # a broken answer is worth asking again
    conn.execute("INSERT INTO answer_cache (key, answer, seconds) VALUES (%s, %s, %s) ON CONFLICT (key) DO NOTHING",
                 (key, Jsonb(answer), seconds))


# ---------------------------------------------------------------- model server

@dataclass
class ModelServer:
    url: str
    key: str
    model: str


class Backend(APIBackend):
    """APIBackend with the key passed in (from the Settings page) instead of read from the environment."""

    def __init__(self, server: ModelServer):
        # Thinking off, as in every evaluated run on our own vLLM server (APIBackend spells it right for OpenRouter).
        # Few retries: fail fast when offline.
        super().__init__(server.model, server.url, api_key_env="-", max_retries=2, no_thinking=True)
        self._api_key = server.key

    def _key(self) -> str:
        return self._api_key


def check_server(server: ModelServer | None, timeout: float = 6.0) -> dict:
    if not server or not server.url:
        return {"online": False, "configured": False, "error": "No model server set yet. Add its address on the Settings page."}
    base = server.url.rstrip("/")
    headers = {"Authorization": f"Bearer {server.key}", "User-Agent": "ardook-grant-screener/1.0"}
    provider = provider_of(base)
    if provider == "anthropic":  # Anthropic's model list wants its own key header
        headers.update({"x-api-key": server.key, "anthropic-version": "2023-06-01"})
    try:
        if provider == "openrouter":  # OpenRouter lists models without a key, so check the key on its own
            urllib.request.urlopen(urllib.request.Request(f"{base}/key", headers=headers), timeout=timeout).close()
        with urllib.request.urlopen(urllib.request.Request(f"{base}/models", headers=headers), timeout=timeout) as response:
            models = [m.get("id") for m in json.loads(response.read()).get("data", [])]
    except urllib.error.HTTPError as e:
        message = "The key was rejected" if e.code in (401, 403) else f"Server answered {e.code}"
        return {"online": False, "configured": True, "error": message}
    except (OSError, ValueError) as e:
        hint = " Is the GPU running?" if provider == "vllm" else ""
        return {"online": False, "configured": True, "error": f"Not reachable ({type(e).__name__}).{hint}"}
    serves = server.model in models
    return {"online": serves, "configured": True, "models": models if len(models) <= 5 else [],  # OpenRouter has hundreds
            "error": None if serves else (f"Server is up but serves {', '.join(models) or 'no model'}, not {server.model}"
                                          if len(models) <= 5 else f"This server has no model named {server.model}")}


# ---------------------------------------------------------------- screening

@dataclass
class Plan:
    """Every model answer one grant needs: (cache key, how to ask)."""
    checklist: dict  # group name -> cache key
    judge_key: str
    judge_prompt: tuple  # (version, user prompt, sample)
    examples: list[Example]


def plan(profile: Profile, retriever: Retriever, text: str) -> Plan:
    keys = {name: AnswerCache.key(name, profile.groups[name].version, text) for name in GROUP_ORDER}
    judge = Judge(None, None, profile.judge_text, retriever, k=JUDGE_K)
    examples = retriever.top_k(text, JUDGE_K)
    version, user, sample = judge.requests(text)[0]
    return Plan(keys, AnswerCache.key("judge", version, user), (version, user, sample), examples)


def needs_model(conn, p: Plan) -> bool:
    keys = [k for n, k in p.checklist.items() if n not in OPTIONAL_GROUPS] + [p.judge_key]
    return any(cached(conn, k) is None for k in keys)


def screen(conn, profile: Profile, retriever: Retriever, grant: dict, server: ModelServer | None) -> dict:
    """Run the final system on one grant. Raises APIError if an answer is needed and the server fails."""
    start = time.perf_counter()
    text = grant["text"]
    p = plan(profile, retriever, text)
    answers = {key: cached(conn, key) for key in [*p.checklist.values(), p.judge_key]}
    todo = [k for k, v in answers.items() if v is None]
    if todo:
        if server is None:
            raise APIError("No model server set")
        backend = Backend(server)
        judge = Judge(backend, None, profile.judge_text, retriever, k=JUDGE_K)
        by_key = {k: name for name, k in p.checklist.items()}

        def ask(key: str):
            t = time.perf_counter()
            if key == p.judge_key:
                answer = judge.ask(*p.judge_prompt)
            else:
                answer = backend.ask(text, profile.groups[by_key[key]])  # same prompt as run_pipeline.py
            return key, answer, time.perf_counter() - t

        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            for key, answer, seconds in pool.map(ask, todo):
                answers[key] = answer
                store(conn, key, answer, seconds)

    raw = {name: answers[key] for name, key in p.checklist.items()}
    checklist = process({"id": grant.get("id", 0), "program": grant["program"], "text": text,
                         "closed": grant.get("closed", False), "deadline": grant.get("fields", {}).get("Deadline", "")},
                        raw, profile.groups, profile.facts)
    judged = answers[p.judge_key] if isinstance(answers[p.judge_key], dict) else {"_error": "no answer"}
    judge_fit = map_fit(judged.get("fit")) if "_error" not in judged else None
    ruled_out = checklist.eligibility == "Not a lead"
    fit = "Low" if ruled_out else (judge_fit or "Moderate")
    notes = [n for n in checklist.notes.split(", ") if n]
    if judge_fit is None:
        notes.append("Fit judge gave no valid answer, needs review")
    return {
        "fit": fit,
        "eligibility": checklist.eligibility,  # Lead / Conditional lead / Not a lead
        "why": checklist.eligibility_why if ruled_out else str(judged.get("reason", "")),
        "eligibility_why": checklist.eligibility_why,
        "check": checklist.check,
        "notes": ", ".join(dict.fromkeys(notes)),
        "needs_review": checklist.needs_review or judge_fit is None,
        "judge_fit": judge_fit,
        "judge_reason": str(judged.get("reason", "")),
        "checklist_fit": checklist.fit,
        "theme_areas": checklist.theme_areas,
        "location": checklist.location,
        "evidence": [e for e in checklist.evidence.split(" | ") if e],
        "examples": [{"program": _program_of(e.text), "fit": e.label, "source": e.source} for e in p.examples[:6]],
        "from_cache": not todo,
        "seconds": round(time.perf_counter() - start, 1),
        "model": server.model if (todo and server) else "Qwen/Qwen3-32B",
    }


def _program_of(text: str) -> str:
    first = text.splitlines()[0] if text else ""
    return first.split(":", 1)[1].strip() if first.lower().startswith("program:") else first[:80]

