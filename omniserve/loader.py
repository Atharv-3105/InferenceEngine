"""Load safetensors checkpoints into a flat {name: tensor} dict."""
from pathlib import Path

import torch
from safetensors import safe_open


def load_weights(model_dir: str | Path, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    # Big models are split into model-00001-of-0000N.safetensors shards; small ones have
    # a single model.safetensors. Globbing handles both. Sorting keeps load order stable.
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")

    weights: dict[str, torch.Tensor] = {}
    for file in files:
        # framework="pt" returns torch tensors; the file is memory-mapped, not read whole.
        with safe_open(file, framework="pt", device="cpu") as f:
            for name in f.keys():
                # .to(dtype) allocates a new fp32 tensor; for bf16 sources this is exact.
                weights[name] = f.get_tensor(name).to(dtype)
    return weights