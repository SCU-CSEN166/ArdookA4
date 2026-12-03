"""Paths and settings for the grant screener web service."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))  # the ardook_grants package the evaluation used

BUNDLE = REPO_ROOT / "reproduce" / "bundle"
SPONSOR_CSV = BUNDLE / "data" / "real_grants.csv"  # the sponsor's rated grants: the judge's examples
SYNTHETIC_CSV = BUNDLE / "data" / "synthetic_ardook_data.csv"  # its "pool" split: more Ardook Data examples
# Qwen3-32B answers from our evaluation runs, read-only: a grant already screened there needs no model server.
BUNDLED_CACHES = [BUNDLE / "cache" / "checklist__qwen-qwen3-32b.json", BUNDLE / "cache" / "judge__qwen-qwen3-32b.json"]

DEFAULT_MODEL = "Qwen/Qwen3-32B"
JUDGE_K = 16  # similar rated grants shown to the judge; 16 was best on held-out data
MAX_GRANTS_PER_BATCH = 300
STALE_MINUTES = 6  # a grant "running" longer than this was abandoned (closed tab, timeout) and can be retried


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default
