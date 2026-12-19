import json 
from dataclasses import dataclass 
from pathlib import Path 

SUPPORTED_ARCHITECTURES = {"Qwen3ForCausalLM"}

def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding = "utf-8"))

@dataclass(frozen=True)  # frozen: config is read once and never mutated
class ModelConfig:
    architecture: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    max_position_embeddings: int
    tie_word_embeddings: bool


def load_model_config(model_dir: str | Path) -> ModelConfig:
    raw = read_json(Path(model_dir) / "config.json")

    arch = raw["architectures"][0]
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"unsupported architecture {arch!r}; supported: {sorted(SUPPORTED_ARCHITECTURES)}")

    num_heads = raw["num_attention_heads"]

    # Newer transformers versions write RoPE settings under "rope_parameters";
    # checkpoints saved earlier use a top-level "rope_theta". Accept both.
    rope_theta = raw.get("rope_theta") or raw.get("rope_parameters", {}).get("rope_theta", 10000.0)

    return ModelConfig(
        architecture=arch,
        vocab_size=raw["vocab_size"],
        hidden_size=raw["hidden_size"],
        intermediate_size=raw["intermediate_size"],
        num_layers=raw["num_hidden_layers"],
        num_heads=num_heads,
        # Models without GQA omit this field: every query head has its own KV head.
        num_kv_heads=raw.get("num_key_value_heads", num_heads),
        # Qwen3 states head_dim explicitly (128, not 1024 // 16 = 64). Most older models
        # don't, and then it's derived. Explicit always wins.
        head_dim=raw.get("head_dim") or raw["hidden_size"] // num_heads,
        rope_theta=float(rope_theta),
        rms_norm_eps=float(raw["rms_norm_eps"]),
        max_position_embeddings=raw["max_position_embeddings"],
        tie_word_embeddings=raw.get("tie_word_embeddings", False),
    )


@dataclass(frozen=True)
class GenerationDefaults:
    eos_token_ids: frozenset[int]
    temperature: float   # 0.0 means greedy
    top_k: int           # 0 means disabled
    top_p: float         # 1.0 means disabled


def load_generation_defaults(model_dir: str | Path) -> GenerationDefaults:
    model_dir = Path(model_dir)
    model_cfg = read_json(model_dir / "config.json")
    gen_path = model_dir / "generation_config.json"
    gen = read_json(gen_path) if gen_path.exists() else {}

    # EOS may be an int, a list of ints, or missing; generation_config wins over config.json.
    eos = gen.get("eos_token_id", model_cfg.get("eos_token_id"))
    if eos is None:
        eos_ids = frozenset()
    elif isinstance(eos, int):
        eos_ids = frozenset({eos})
    else:
        eos_ids = frozenset(eos)

    # HF semantics: sampling settings only apply when do_sample is true; otherwise greedy.
    do_sample = gen.get("do_sample", False)
    return GenerationDefaults(
        eos_token_ids=eos_ids,
        temperature=gen.get("temperature", 1.0) if do_sample else 0.0,
        top_k=gen.get("top_k", 50) if do_sample else 0,   # 50 is HF's built-in default
        top_p=gen.get("top_p", 1.0) if do_sample else 1.0,
    )