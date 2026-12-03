"""MiniLM sentence embeddings with ONNX Runtime instead of PyTorch.

Same model, tokenizer settings and pooling as ardook_grants.judge.Retriever (all-MiniLM-L6-v2, max 256 tokens,
mean pooling, L2 normalization), so retrieval picks the same examples, but without a 700 MB PyTorch install.
The model files come from the official sentence-transformers repository on Hugging Face. The Docker image bakes
them in at build time (MINILM_DIR); elsewhere they are downloaded once into a cache folder.
"""

import os
import threading
import urllib.request
from pathlib import Path

import numpy as np

REPO = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
FILES = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}
MAX_TOKENS = 256

_lock = threading.Lock()
_loaded = None


def model_dir() -> Path:
    return Path(os.environ.get("MINILM_DIR") or Path(os.environ.get("TMPDIR", "/tmp")) / "minilm")


def download(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        target = dest / name
        if target.exists():
            continue
        tmp = target.with_suffix(".part")
        request = urllib.request.Request(f"{REPO}/{remote}", headers={"User-Agent": "ardook-grant-screener/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        tmp.replace(target)


def _load():
    global _loaded
    with _lock:
        if _loaded is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            folder = model_dir()
            download(folder)
            tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            tokenizer.enable_truncation(MAX_TOKENS)
            tokenizer.enable_padding()
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
            _loaded = (tokenizer, session, {i.name for i in session.get_inputs()})
    return _loaded


def embed(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """(len(texts), 384) float32, each row unit length."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    tokenizer, session, inputs = _load()
    out = []
    for i in range(0, len(texts), batch_size):
        encodings = tokenizer.encode_batch(texts[i : i + batch_size])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = session.run(None, feed)[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
    return np.vstack(out).astype(np.float32)
