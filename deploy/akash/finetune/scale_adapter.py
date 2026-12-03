"""Copy a PEFT LoRA adapter with its update scaled by a factor (lora_B * factor): between base (0) and full (1).

  python scale_adapter.py /data/adapter_bf16 /data/adapter_half 0.5
"""

import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

src, dst, factor = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name == "adapter_model.safetensors":
        weights = {k: (v * factor if "lora_B" in k else v).contiguous() for k, v in load_file(f).items()}
        save_file(weights, dst / f.name, metadata={"format": "pt"})
    elif f.is_file():
        shutil.copy(f, dst / f.name)
print(f"{dst}: lora_B x {factor}")
