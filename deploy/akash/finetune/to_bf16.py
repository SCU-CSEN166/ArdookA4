"""Copy a PEFT adapter with its weights cast to bf16 (half the size of PEFT's fp32 copy; vLLM serves in bf16).

  python to_bf16.py /data/adapter /data/adapter_bf16
"""

import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name == "adapter_model.safetensors":
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in load_file(f).items()}, dst / f.name,
                  metadata={"format": "pt"})
    elif f.is_file():
        shutil.copy(f, dst / f.name)
print(f"{dst}: " + ", ".join(f"{f.name} {f.stat().st_size / 2**20:.1f} MB" for f in sorted(dst.iterdir())))
