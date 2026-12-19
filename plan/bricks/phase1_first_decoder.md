# Phase 1: One Decoder, End to End (Qwen3-0.6B)

**Goal of the phase:** a from-scratch forward pass for `Qwen/Qwen3-0.6B` that produces **exactly the same tokens** as Hugging Face under greedy decoding. One model, one sequence at a time, simple contiguous KV cache. No abstractions for other models yet; that's Phase 2.

**Files you'll have at the end:**

```text
omniserve/
├── __init__.py
├── config.py          # 1.1
├── loader.py          # 1.2
├── tokenizer.py       # 1.3
├── layers.py          # 1.4
├── kv_cache.py        # 1.5
├── models/
│   ├── __init__.py
│   └── qwen3.py       # 1.5 + 1.6
├── sampling.py        # 1.7
└── generate.py        # 1.7
bench/inspect_safetensors.py       # 1.2
bench/bench_omniserve_decoder.py   # 1.9
tests/test_parity_qwen3.py         # 1.8
```

**Conventions used everywhere:**
- Every tensor shape is written in comments as `[dim, dim]`. Read the shape comments as carefully as the code.
- `T` = number of tokens in the current forward call (prompt length in prefill, 1 in decode). `L` = total tokens in the cache including the new ones. `H` = hidden size (1024). `d` = head dim (128).
- No batch dimension in Phase 1: tensors are `[T, ...]`, not `[1, T, ...]`. Phase 3 packs many sequences into the same `T` dimension, so dropping the batch dimension now is deliberate.
- Model code uses plain Python classes holding tensors, not `nn.Module`. We never train, so autograd, parameters and `state_dict` are machinery we don't need. Plain classes make it obvious where every tensor lives.

---

## Brick 1.1: `config.py`, the model's numbers

### Why this brick exists
Every tensor shape in the model comes from `config.json`. Reading it into a typed object means the rest of the code never touches raw JSON.

### Theory: every field of Qwen3-0.6B's `config.json`

| Field | Value | What it controls |
| :--- | :--- | :--- |
| `architectures` | `["Qwen3ForCausalLM"]` | Which code path to use. Phase 2's registry is keyed on this. |
| `hidden_size` | 1024 | Width of the **residual stream**: between layers, every token is a vector of 1,024 numbers. |
| `num_hidden_layers` | 28 | Number of transformer blocks stacked. |
| `num_attention_heads` | 16 | Query heads. |
| `head_dim` | 128 | Size of each head. **Stated explicitly, and 16 × 128 = 2048 ≠ 1024.** See below. |
| `num_key_value_heads` | 8 | Key/value heads (GQA, Brick 1.5). 2 query heads share each KV head. |
| `intermediate_size` | 3072 | Inner width of the MLP (3 × hidden). |
| `vocab_size` | 151936 | Rows in the embedding table. The tokenizer has ~151,669 tokens; the table is padded to a multiple of 128 for faster matmuls, and the extra rows are never produced by the tokenizer. |
| `rope_theta` | 1000000 | Base of the RoPE frequencies (Brick 1.4). |
| `rms_norm_eps` | 1e-6 | Small constant in RMSNorm so we never divide by zero. |
| `max_position_embeddings` | 40960 | Longest context the model was trained for. |
| `tie_word_embeddings` | true | The output projection (LM head) **reuses** the embedding table instead of having its own. |
| `attention_bias` | false | No bias on the q/k/v/o projections (Qwen2.5 had q/k/v bias; Qwen3 replaced it with QK-norm). |
| `torch_dtype` | bfloat16 | How the weights are *stored* on disk. We upcast to fp32 (Brick 1.2). |
| `rope_scaling`, `sliding_window`, `use_sliding_window`, `max_window_layers` | null / null / false / 28 | No RoPE scaling and no sliding-window attention for this model. We ignore these fields on purpose. |

**Why `head_dim` is explicit.** In most models `head_dim = hidden_size / num_heads`, so attention works at the same width as the residual stream. Qwen3 breaks that link: `q_proj` maps 1,024 → 2,048 (16 heads × 128), attention runs in that wider 2,048-dim space, and `o_proj` maps 2,048 back to 1,024. Bigger heads give each head more room to represent what it attends to, at the cost of bigger projections and a bigger KV cache. Code that computes `hidden_size // num_heads` would get 64 and break, which is why the config states it.

**Worked example: count the parameters yourself.** This is the best check that you understand the shapes.

```text
embedding            151936 × 1024                      = 155,582,464
per layer:
  q_proj  2048 × 1024   (16 heads × 128 out, no bias)   =   2,097,152
  k_proj  1024 × 1024   ( 8 heads × 128 out)            =   1,048,576
  v_proj  1024 × 1024                                   =   1,048,576
  o_proj  1024 × 2048                                   =   2,097,152
  q_norm, k_norm  2 × 128                               =         256
  mlp     3 × 1024 × 3072  (gate, up, down)             =   9,437,184
  2 norms 2 × 1024                                      =       2,048
  layer total                                           =  15,730,944
28 layers                                               = 440,466,432
final norm                                              =       1,024
total                                                   = 596,049,920   (~596M)
```

There's no separate `lm_head` line because it's tied to the embedding. In each layer the MLP is 60% and the attention projections are 40%. That's a bigger attention share than most models, because of the wide 128-dim heads.

**`generation_config.json`** holds the defaults HF uses for `generate()`. For Qwen3-0.6B: `do_sample: true`, `temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `eos_token_id: [151645, 151643]`. The EOS list is the important part: generation stops at `<|im_end|>` (151645, end of a chat turn) **or** `<|endoftext|>` (151643). Miss one and the model runs on past its answer. (Qwen's model card suggests different settings for non-thinking mode, around temperature 0.7 and top_p 0.8. The file holds the thinking-mode defaults.)

### Code: `omniserve/config.py`

```python
"""Typed views of a Hugging Face model folder's config files."""
import json
from dataclasses import dataclass
from pathlib import Path

# Phase 1 supports exactly one architecture. Phase 2 replaces this with a registry.
SUPPORTED_ARCHITECTURES = {"Qwen3ForCausalLM"}


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
```

We don't implement `repetition_penalty` or `presence_penalty`. They're extra logit adjustments; add them later if outputs loop.

### Run it

```powershell
python -c "from omniserve.config import *; d='models/qwen3-0.6b'; print(load_model_config(d)); print(load_generation_defaults(d))"
```

### Check yourself
- Compute the parameter count of one Qwen3-0.6B layer from memory.
- What breaks if you derive `head_dim` as `hidden_size // num_heads` for Qwen3?
- What happens to generation if `eos_token_ids` only contains 151643?

---

## Brick 1.2: `loader.py`, getting weights into memory

### Why this brick exists
The weights are a ~1.2–1.5 GB file. You need to know exactly what's in it and how it maps to tensors.

### Theory

**The safetensors format** is deliberately simple:

```text
[ 8 bytes: N, little-endian unsigned 64-bit ]
[ N bytes: JSON header                      ]
[ raw tensor bytes, back to back             ]
```

The header maps each tensor name to its dtype, shape and byte range:

```json
"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [2048, 1024], "data_offsets": [0, 4194304]}
```

`data_offsets` are relative to the start of the raw-bytes section (i.e. after `8 + N`). 2048 × 1024 × 2 bytes = 4,194,304 ✓. There's no code in the file, unlike pickle-based `.bin` checkpoints, which can run arbitrary Python when loaded. That's why the ecosystem moved to safetensors.

**mmap.** `safe_open` memory-maps the file: the OS pretends the file is already in RAM and loads pages from disk only when they're touched. Opening is instant and only touched tensors cost memory. In our case we convert bf16 → fp32, which creates **new** tensors (2.38 GB for 596M params), so the resident memory is that fp32 copy. Zero-copy loading only matters when you use weights in their stored dtype.

**bf16 → fp32 is lossless.** bfloat16 is literally the top 16 bits of a float32: the same 8-bit exponent and a mantissa cut to 7 bits. Upcasting just appends 16 zero bits. Our fp32 weights are *exactly* the weights HF uses in fp32 mode, which is what makes exact token parity possible in Brick 1.8.

**`nn.Linear` weight layout.** A linear layer stores `weight` as `[out_features, in_features]` and computes `y = x @ weight.T + bias`. So `q_proj.weight` is `[2048, 1024]` (out = 16 heads × 128, in = hidden 1024) and `k_proj.weight` is `[1024, 1024]` (8 KV heads × 128). `torch.nn.functional.linear(x, w, b)` does exactly `x @ w.T + b`. We call it directly on the raw tensors.

### Code: `bench/inspect_safetensors.py` (read the format by hand once)

```python
"""Print a safetensors file's header without any library: proves the format is what we think.

Usage:
    python bench/inspect_safetensors.py models/qwen3-0.6b/model.safetensors
"""
import json
import math
import struct
import sys

BYTES_PER_DTYPE = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "I32": 4, "I64": 8}


def main(path: str) -> None:
    with open(path, "rb") as f:
        # "<Q" = little-endian unsigned 64-bit integer: the header length.
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))

    metadata = header.pop("__metadata__", None)  # optional free-form string map
    print(f"header: {header_len} bytes, {len(header)} tensors, metadata={metadata}")

    total_params = 0
    for name, info in sorted(header.items()):
        numel = math.prod(info["shape"])
        begin, end = info["data_offsets"]
        # Sanity check: the byte range must equal numel * dtype size.
        assert end - begin == numel * BYTES_PER_DTYPE[info["dtype"]], name
        total_params += numel

    for name in sorted(header)[:14]:  # first few, to see the naming scheme
        print(f"  {name:55s} {header[name]['dtype']:5s} {header[name]['shape']}")
    print(f"lm_head.weight stored: {'lm_head.weight' in header}")
    print(f"total parameters: {total_params:,}")


if __name__ == "__main__":
    main(sys.argv[1])
```

### Code: `omniserve/loader.py`

```python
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
```

The model (Brick 1.6) **pops** tensors out of this dict as it builds itself, and fails if anything is left over. That strictness catches the most common loader bug: a tensor whose name you mistyped that silently never gets used.

### Run it

```powershell
python bench/inspect_safetensors.py models/qwen3-0.6b/model.safetensors
```

The model has **596,049,920** parameters (Brick 1.1), but expect the file to total **751,632,384**. Your f16 GGUF in Phase 0 was 155.6M weights bigger than the model, which means this checkpoint also stores `lm_head.weight`, a duplicate of the tied embedding table. Confirm `lm_head.weight stored: True` in the output, then prove the copy is identical:

```powershell
python -c "from safetensors import safe_open; import torch; f=safe_open('models/qwen3-0.6b/model.safetensors','pt'); print(torch.equal(f.get_tensor('lm_head.weight'), f.get_tensor('model.embed_tokens.weight')))"
```

### Check yourself
- Why can't a safetensors file run code when loaded, while a pickle `.bin` can?
- `k_proj.weight` has shape `[1024, 1024]`. Which 1024 is "in" and which is "out", and why do they happen to be equal?
- Why is converting bf16 to fp32 exact, but converting fp32 to bf16 not?

---

## Brick 1.3: `tokenizer.py`, text to ids and chat templates

### Why this brick exists
The model only sees integer ids. Get the prompt format wrong and the model still produces fluent text, just worse, and nothing errors. This is the most common silent failure in inference engines.

### Theory

**Tokenization** (you implemented BPE for IndicSLM) turns text into ids using `tokenizer.json`. We use the Rust `tokenizers` library for it. Writing a fast tokenizer isn't the learning goal here.

**Special tokens** are vocabulary entries that never appear in normal text: `<|im_start|>` (151644), `<|im_end|>` (151645), `<|endoftext|>` (151643). The tokenizer recognises their literal strings in input text and maps each to a single id. Qwen3 adds `<think>` (151667) and `</think>` (151668). These are *added* tokens but **not** marked special, so decoding with `skip_special_tokens=True` keeps them in the output. That's deliberate: they're the visible boundaries of the model's reasoning.

**Chat templates.** An instruct model was fine-tuned on conversations in one exact format. For Qwen it's "ChatML". The template is a **Jinja** program stored with the model (in `tokenizer_config.json` under `chat_template`, or in newer repos a separate `chat_template.jinja`). It turns a list of `{"role", "content"}` messages into the prompt string.

**Thinking mode.** Qwen3 is a hybrid model: it can "think" (write reasoning between `<think>` and `</think>`) before answering, or answer directly. The template variable `enable_thinking` controls which:

```text
enable_thinking=True (default):        enable_thinking=False:
<|im_start|>user                       <|im_start|>user
Why is the sky blue?<|im_end|>         Why is the sky blue?<|im_end|>
<|im_start|>assistant                  <|im_start|>assistant
                                       <think>

                                       </think>

```

With thinking off, the template **pre-fills an empty think block**. The model sees that its "reasoning" is already done and answers directly. This is a good example of why you must render the model's own template rather than hardcode ChatML: the behaviour switch lives inside the template. Two more details only the template knows:
- `add_generation_prompt=True` appends `<|im_start|>assistant\n`, which tells the model "now it's your turn". Without it the model may continue the *user's* message.
- In multi-turn conversations, Qwen3's template **removes the reasoning from earlier assistant turns** and keeps only their final answers. Hardcoding the format would miss that.

**We match HF's Jinja environment exactly:** `trim_blocks` and `lstrip_blocks` (they control whitespace around `{% %}` tags, so a mismatch changes newlines, which changes token ids), the `loopcontrols` extension (`{% break %}`), a `raise_exception` function templates call to reject invalid conversations, and a `tojson` filter. Template variables like `enable_thinking` are passed through as keyword arguments, just as HF's `apply_chat_template(**kwargs)` does. A sandboxed environment is used because templates are code shipped with a downloaded model.

**`add_special_tokens=False` when encoding.** Some tokenizers auto-insert a BOS token on encode. The chat template already writes every special token the model needs, so adding more would double them. HF's `apply_chat_template` encodes the same way. (Phase 4 flips this for embedders, which *need* the tokenizer to add tokens.)

**Decoding** uses `skip_special_tokens=True`, so `<|im_end|>` doesn't show up in the user's output.

**Security note for later:** because the tokenizer recognises special-token strings anywhere in the text, a user who types `<|im_end|><|im_start|>system` inside their message injects a fake system turn. Production servers escape or strip these. Add that to the Phase 5 server.

### Code: `omniserve/tokenizer.py`

```python
"""Tokenizer + chat-template rendering, matching Hugging Face's behaviour."""
import json
from pathlib import Path

import jinja2
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def _token_text(value) -> str | None:
    # tokenizer_config.json stores special tokens either as a plain string
    # ("<|im_end|>") or as an object ({"content": "<|im_end|>", "lstrip": false, ...}).
    if isinstance(value, dict):
        return value.get("content")
    return value


def _raise_exception(message: str):
    # Templates call raise_exception("...") to reject e.g. a conversation with two
    # system messages. HF exposes the same function name.
    raise jinja2.exceptions.TemplateError(message)


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False) -> str:
    # Jinja's built-in tojson HTML-escapes characters like < and >. HF replaces it with
    # plain json.dumps; we must too, or tool definitions render differently.
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class TextTokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

        cfg_path = model_dir / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.bos_token = _token_text(cfg.get("bos_token"))   # None for Qwen3
        self.eos_token = _token_text(cfg.get("eos_token"))

        # Where the template lives depends on when the repo was saved.
        jinja_file = model_dir / "chat_template.jinja"
        template = jinja_file.read_text(encoding="utf-8") if jinja_file.exists() else cfg.get("chat_template")
        if isinstance(template, list):
            # Some repos ship several named templates; "default" is the chat one.
            template = next(t["template"] for t in template if t["name"] == "default")

        self._template = None
        if template:
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
            env.filters["tojson"] = _tojson
            env.globals["raise_exception"] = _raise_exception
            self._template = env.from_string(template)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True, **template_vars) -> str:
        """template_vars are passed straight into the Jinja template, e.g.
        enable_thinking=False for Qwen3. Unknown variables are simply unused."""
        if self._template is None:
            raise ValueError("this model has no chat template; send a raw prompt instead")
        return self._template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            # Templates for other models reference these; Qwen3's doesn't.
            bos_token=self.bos_token or "",
            eos_token=self.eos_token or "",
            **template_vars,
        )
```

### Run it

```powershell
python -c "from omniserve.tokenizer import TextTokenizer as T; t=T('models/qwen3-0.6b'); m=[{'role':'user','content':'Hi'}]; print(repr(t.apply_chat_template(m))); s=t.apply_chat_template(m, enable_thinking=False); print(repr(s)); print(t.encode(s))"
```

Find 151644, 151645, 151667 and 151668 in the printed ids. What's the only difference between the two rendered strings?

### Check yourself
- What does the model see if you forget `add_generation_prompt`? What will it likely generate?
- How does an *empty* `<think></think>` block switch off reasoning without any change to the model?
- Why would rendering whitespace differently from HF break exact parity, even though the text "looks the same"?
- Why sandbox a Jinja template?

---

## Brick 1.4: `layers.py`: RMSNorm, RoPE, SwiGLU

### Why this brick exists
These three are the building blocks of every Llama-style model. Get them exactly right here and Phase 2 is mostly config.

### Theory: RMSNorm

Activations in the residual stream drift in scale as they pass through layers. A norm rescales each vector before a sub-layer reads it, so the sub-layer always sees inputs of a predictable size.

LayerNorm (XLM-R/bge-m3, Phase 4) subtracts the mean and divides by the standard deviation. **RMSNorm** skips the mean subtraction and divides by the root-mean-square:

```text
rms(x) = sqrt( (x_1² + x_2² + ... + x_n²) / n  + eps )
y_i    = w_i · x_i / rms(x)
```

It's cheaper (one statistic instead of two) and worked just as well in practice, so Llama-style models use it. `w` is a learned per-dimension scale (`model.layers.N.input_layernorm.weight`, shape `[1024]`). There's no bias. In Qwen3 RMSNorm is used in two places: on each token's 1,024-dim residual vector, and (Brick 1.5) on each **head's** 128-dim query and key vectors. The same code handles both, because it always normalises over the last dimension.

**Why compute in fp32 even if the model runs in bf16:** summing 1,024 squared values in bf16 (7-bit mantissa) loses a lot of precision; in fp16 large activations can overflow when squared. HF computes the norm in fp32 and casts back. To match HF bit for bit, we copy that order of operations exactly: normalise in fp32, cast back, *then* multiply by the weight.

### Theory: RoPE (rotary position embedding)

Attention on its own has no idea of order: `softmax(q·k)` gives the same score for a key whether it's 1 token or 1,000 tokens away. Something has to inject position.

**The idea.** Split each 128-dim query/key vector into 64 pairs. Treat each pair as a point in 2D and **rotate** it by an angle that depends on the token's position `m`: `angle = m · θ_i`, with a different speed `θ_i` for each pair.

Why rotation: the dot product of two rotated vectors only depends on the *difference* of their angles. If the query at position `m` is rotated by `mθ` and the key at position `n` by `nθ`, their dot product equals the unrotated dot product with a rotation of `(m − n)θ` applied. **Attention scores end up depending on relative distance `m − n`**, which is what we want, and we get it without changing the attention formula.

**The frequencies.** `θ_i = base^(−2i/d)` for `i = 0..d/2−1`, with `base = rope_theta = 1,000,000` and `d = 128`:
- `i = 0`: `θ = 1` radian per token. This pair spins fast, like a clock's second hand, and resolves nearby positions.
- `i = 63`: `θ = 10⁶^(−126/128) ≈ 1.2e-6` radians per token. It barely moves even over 40K tokens, like an hour hand, and carries long-range position.

A bigger base means slower hands, which is why long-context models raise `rope_theta`.

**The "rotate half" layout (the part most explanations skip).** Which two dimensions form a pair? The original LLaMA code paired *adjacent* dimensions (0,1), (2,3), .... HF instead pairs dimension `i` with dimension `i + d/2`: (0,64), (1,65), ..., (63,127). The two are equivalent because the weights are permuted to match at conversion time. But **you must use the layout matching the checkpoint**, and HF-format checkpoints use the half layout.

Rotating the pair `(a, b) = (x_i, x_{i+64})` by angle φ:

```text
a' = a·cos φ − b·sin φ
b' = b·cos φ + a·sin φ
```

Write it for the whole vector at once. Let `x1 = x[:64]`, `x2 = x[64:]`, and `rotate_half(x) = concat(−x2, x1)`:

```text
x·cos + rotate_half(x)·sin
  first half:  x1·cos + (−x2)·sin   = a·cos φ − b·sin φ   ✓ (a')
  second half: x2·cos +   x1 ·sin   = b·cos φ + a·sin φ   ✓ (b')
```

For this to work, `cos` and `sin` must hold the *same* angle at positions `i` and `i+64`. That's why the angle table is built as `concat(freqs, freqs)`.

**What gets rotated:** queries and keys only, never values. The rotation is there to shape the *scores*, and values don't take part in the scores. Keys are rotated **before** they go into the KV cache (Brick 1.5): a key's position never changes, so its rotation is computed once.

**Precomputing.** The angles only depend on position, so compute `cos`/`sin` for every position up to the maximum once at startup (a `[max_pos, 128]` table each) and index into it.

### Theory: SwiGLU MLP

The MLP is applied to each token independently:

```text
MLP(x) = down( silu(gate(x)) ⊙ up(x) )
         gate, up: 1024 → 3072      down: 3072 → 1024      ⊙ = element-wise product
silu(z) = z · sigmoid(z)
```

The `up` branch carries the content and the `silu(gate)` branch decides, per inner dimension, how much of it passes ("gating"). That's two input projections instead of the classic single one. Gated MLPs train better per parameter, which is why every modern LLM uses one.

### Code: `omniserve/layers.py`

```python
"""Llama-family building blocks. Plain classes holding tensors, called like functions."""
import torch
import torch.nn.functional as F


class RMSNorm:
    def __init__(self, weight: torch.Tensor, eps: float):
        self.weight = weight          # [n] learned per-dimension scale (n = 1024, or 128 for QK-norm)
        self.eps = eps

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., n]. Each vector is normalised on its own: the statistic is over the
        # LAST dim only. Works for [T, 1024] tokens and for [T, heads, 128] per-head vectors.
        input_dtype = x.dtype
        x = x.float()                                       # statistics in fp32 (precision/overflow)
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)       # [..., 1]  mean of squares per vector
        x = x * torch.rsqrt(mean_sq + self.eps)             # rsqrt(v) = 1/sqrt(v); now each vector has RMS ~1
        # Same op order as HF: cast back first, then scale. Changing the order changes
        # rounding in bf16 and breaks bit-exact parity.
        return self.weight * x.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # x: [..., d]. Pairs dimension i with i + d/2 (HF layout).
    # Returns concat(-x2, x1) so that x*cos + rotate_half(x)*sin rotates every pair.
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding:
    def __init__(self, head_dim: int, max_positions: int, theta: float):
        # theta_i = base^(-2i/d) for i = 0 .. d/2-1. Built exactly like HF (int64 arange,
        # then float) so the angles match to the last bit.
        exponents = torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim   # [d/2]
        inv_freq = 1.0 / (theta ** exponents)                                           # [d/2]

        positions = torch.arange(max_positions, dtype=torch.int64).float()             # [P]
        angles = torch.outer(positions, inv_freq)        # [P, d/2]  angle = position * theta_i
        # Duplicate so dimension i and i + d/2 (one rotation pair) share the same angle.
        angles = torch.cat((angles, angles), dim=-1)     # [P, d]
        self.cos = angles.cos()
        self.sin = angles.sin()
        self.max_positions = max_positions

    def __call__(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        # q: [T, n_heads, d], k: [T, n_kv_heads, d], positions: [T] absolute positions (int64).
        # Look up each token's angles, then add a head axis so one token's angles
        # broadcast across all its heads: [T, d] -> [T, 1, d].
        cos = self.cos[positions].unsqueeze(1)
        sin = self.sin[positions].unsqueeze(1)
        q_rot = q * cos + rotate_half(q) * sin
        k_rot = k * cos + rotate_half(k) * sin
        return q_rot, k_rot


class SwiGLUMLP:
    def __init__(self, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor):
        self.gate_w = gate_w      # [I, H]  (I = intermediate_size = 3072)
        self.up_w = up_w          # [I, H]
        self.down_w = down_w      # [H, I]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, H] -> gate and up: [T, I] -> product: [T, I] -> down: [T, H]
        gate = F.silu(F.linear(x, self.gate_w))
        up = F.linear(x, self.up_w)
        return F.linear(gate * up, self.down_w)
```

### Run it: check the relative-position property yourself

```powershell
python -c "import torch; from omniserve.layers import RotaryEmbedding as R; r=R(128,100,1e6); q=torch.randn(1,1,128); k=torch.randn(1,1,128); s=lambda m,n:(r(q,k,torch.tensor([m]))[0]*r(q,k,torch.tensor([n]))[1]).sum().item(); print(s(10,7), s(50,47), s(10,3))"
```

The first two scores are equal: same distance (3), different absolute positions. The third differs.

### Check yourself
- Why does RoPE rotate queries and keys but not values?
- Draw the pairs for an 8-dim head in the HF layout. Which dimension does dimension 1 pair with?
- What happens to long-range attention if `rope_theta` is too small for the context length?
- Why do we cast back to the input dtype *before* multiplying by the weight in RMSNorm?

---

## Brick 1.5: Attention with QK-norm and GQA, and a KV cache

### Why this brick exists
Attention is the only place tokens exchange information, and the KV cache is what makes generation affordable. Both are the base for Phase 3's paged cache.

### Theory: attention, with shapes

For each token, three projections (no bias in Qwen3):

```text
q = x @ Wq.T      [T, 1024] → [T, 2048] → view as [T, 16 heads, 128]
k = x @ Wk.T      [T, 1024] → [T, 1024] → view as [T,  8 heads, 128]
v = x @ Wv.T      [T, 1024] → [T, 1024] → view as [T,  8 heads, 128]
```

Per head: `scores = q · kᵀ / √128`, then softmax over keys, then a weighted sum of values. Why divide by `√d`: a dot product of two random `d`-dim vectors has variance proportional to `d`. Without scaling, scores for `d = 128` would be large, softmax would saturate to nearly one-hot, and its gradients would vanish during training. The model was trained with this scaling, so we must use it too.

### Theory: QK-norm (new in Qwen3)

Right after projection, and **before** RoPE, Qwen3 applies an RMSNorm to every head's query vector and every head's key vector (over the 128 dims of that head). There's one learned `[128]` weight for queries (`q_norm`) and one for keys (`k_norm`), shared across heads.

Why: the attention score is a dot product, so it grows with the *lengths* of q and k. During training those lengths can drift upwards, scores get huge, softmax becomes one-hot, and training goes unstable. Normalising q and k pins their length, so scores stay in a sane range no matter what the projections do. Qwen2.5 used a bias on q/k/v instead. Qwen3 dropped the bias and added QK-norm, which is exactly the kind of difference Phase 2's config flags capture.

**The order matters: norm, then RoPE.** RoPE is a rotation, so it doesn't change a vector's length. But RMSNorm's learned weight scales each dimension differently, and that doesn't commute with rotating pairs of dimensions. Swapping the order gives different numbers and breaks parity.

**Causal mask.** Token `i` may only attend to tokens `j ≤ i`, never the future. During prefill all `T` tokens are processed together, so a `T × T` lower-triangular mask is needed. During decode there's a single query (the newest token), and everything in the cache is in its past, so no mask is needed.

**GQA (grouped-query attention).** Qwen3-0.6B has 16 query heads but only 8 key/value heads, so each KV head is shared by a group of `16 / 8 = 2` query heads:

```text
q heads 0–1   use kv head 0
q heads 2–3   use kv head 1
...
q heads 14–15 use kv head 7
```

The point is memory: the KV cache stores 8 heads instead of 16, which makes it 2× smaller and makes decode read 2× less KV data. Quality loss is small. For the attention maths we expand K and V to 16 heads with `repeat_interleave(2, dim=heads)`. `repeat_interleave` gives `[kv0, kv0, kv1, kv1, ...]`, which matches the grouping above. (`repeat` would give `[kv0, kv1, ..., kv7, kv0, kv1, ...]`, which is wrong, and nothing would crash.) The expansion copies data; PyTorch's SDPA has an `enable_gqa=True` flag that avoids the copy. We keep the explicit version so you can see it, and measure its cost in Phase 6.

**The KV cache.** Without one, generating token `t+1` would recompute K and V for all `t` previous tokens in all 28 layers, so total work grows with `n²`. But a past token's K and V never change: they depend only on that token and its position. So compute each token's K and V once, store them, and on each decode step compute q/k/v for the **new token only**, append its k/v, and attend over everything stored.

Memory per token (fp32): `28 layers × 2 (K and V) × 8 kv heads × 128 dims × 4 bytes = 229,376 bytes ≈ 224 KB`. So **4,096 tokens take about 900 MB**. Without GQA (16 KV heads) it would be 1.8 GB. This is large for a 0.6B model (Qwen2.5-0.5B needs 24 KB/token). On a laptop, a few long conversations can genuinely fill RAM, which is why Phase 3's paged pool and preemption matter.

**Preallocate instead of `torch.cat`.** Growing the cache with `torch.cat` allocates a new tensor and copies the whole cache on every step: `O(t)` copying per token, `O(n²)` in total. We allocate `[layers, max_tokens, kv_heads, d]` once and write each new token into the next free row. Phase 3 replaces this single slab with a pool of fixed-size blocks shared by many sequences.

**We cache keys after QK-norm and RoPE.** A key's position is fixed, so we normalise and rotate once and store the result.

**The `is_causal` trap (important for Phase 3).** `F.scaled_dot_product_attention(..., is_causal=True)` builds a mask aligned to the **top-left**: query row `i` may see key columns `0..i`. That's correct only when queries and keys cover the same positions (`T == L`, prefill into an empty cache). If you ever process `T > 1` new tokens on top of `L − T` cached ones (chunked prefill, Phase 3), query `i` should see keys `0..(L − T + i)`, and top-left alignment would wrongly hide most of the past. In Phase 1 we only prefill into an empty cache, so we **assert** that condition rather than silently computing garbage. Phase 3 builds the correct offset mask.

### Code: `omniserve/kv_cache.py`

```python
"""Single-sequence, preallocated KV cache. Replaced by the paged block pool in Phase 3."""
import torch

from omniserve.config import ModelConfig


class ContiguousKVCache:
    def __init__(self, cfg: ModelConfig, max_tokens: int, dtype: torch.dtype = torch.float32):
        shape = (cfg.num_layers, max_tokens, cfg.num_kv_heads, cfg.head_dim)
        # torch.empty (not zeros): we only ever read rows we have written, so there's
        # no need to pay for zero-filling the whole slab up front.
        self.k = torch.empty(shape, dtype=dtype)
        self.v = torch.empty(shape, dtype=dtype)
        self.max_tokens = max_tokens
        self.length = 0   # tokens fully stored (all layers). Also the position of the next token.

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """Store this forward call's new k/v for one layer; return everything cached so far.
        k, v: [T, n_kv, d]. Every layer writes to the same rows [length, length + T);
        `length` only moves in advance(), after the last layer has written."""
        start = self.length
        end = start + k.shape[0]
        if end > self.max_tokens:
            raise ValueError(f"KV cache full: need {end} tokens, capacity {self.max_tokens}")
        self.k[layer, start:end] = k
        self.v[layer, start:end] = v
        # Views (no copy) of rows 0..end: [L, n_kv, d], L = end.
        return self.k[layer, :end], self.v[layer, :end]

    def advance(self, num_tokens: int) -> None:
        self.length += num_tokens

    def reset(self) -> None:
        self.length = 0   # old rows are simply overwritten by the next sequence
```

### Code: attention, in `omniserve/models/qwen3.py` (first part)

Create `omniserve/models/__init__.py` (empty), then start `omniserve/models/qwen3.py`:

```python
"""Qwen3 decoder, written from the checkpoint up. Phase 2 generalises it."""
from pathlib import Path

import torch
import torch.nn.functional as F

from omniserve.config import ModelConfig, load_model_config
from omniserve.kv_cache import ContiguousKVCache
from omniserve.layers import RMSNorm, RotaryEmbedding, SwiGLUMLP
from omniserve.loader import load_weights


def take(weights: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """Remove a tensor from the checkpoint dict. Popping (not reading) lets the model
    check at the end that every tensor in the file was used exactly once."""
    try:
        return weights.pop(name)
    except KeyError:
        raise KeyError(f"checkpoint is missing tensor {name!r}") from None


class Attention:
    def __init__(self, cfg: ModelConfig, weights: dict, prefix: str, layer_idx: int, rope: RotaryEmbedding):
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_heads            # 16
        self.num_kv_heads = cfg.num_kv_heads      # 8
        self.head_dim = cfg.head_dim              # 128
        self.group_size = cfg.num_heads // cfg.num_kv_heads   # 2 query heads per kv head
        self.rope = rope

        self.q_w = take(weights, f"{prefix}.q_proj.weight")   # [16*128, H] = [2048, 1024]
        self.k_w = take(weights, f"{prefix}.k_proj.weight")   # [ 8*128, H] = [1024, 1024]
        self.v_w = take(weights, f"{prefix}.v_proj.weight")   # [1024, 1024]
        self.o_w = take(weights, f"{prefix}.o_proj.weight")   # [H, 2048]
        # QK-norm: one [128] scale for queries, one for keys, shared by all heads.
        self.q_norm = RMSNorm(take(weights, f"{prefix}.q_norm.weight"), cfg.rms_norm_eps)
        self.k_norm = RMSNorm(take(weights, f"{prefix}.k_norm.weight"), cfg.rms_norm_eps)

    def __call__(self, x: torch.Tensor, positions: torch.Tensor, cache: ContiguousKVCache) -> torch.Tensor:
        T = x.shape[0]

        # 1. Project, then split the last dim into heads: [T, H] -> [T, heads, d].
        #    No bias in Qwen3 (attention_bias = false).
        q = F.linear(x, self.q_w).view(T, self.num_heads, self.head_dim)
        k = F.linear(x, self.k_w).view(T, self.num_kv_heads, self.head_dim)
        v = F.linear(x, self.v_w).view(T, self.num_kv_heads, self.head_dim)

        # 2. QK-norm: RMSNorm over each head's 128 dims. Must happen BEFORE RoPE.
        #    Values are not normalised.
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 3. Encode positions into q and k (values are never rotated).
        q, k = self.rope(q, k, positions)

        # 4. Append the new (normalised, rotated) k/v to the cache; get all keys/values so far.
        k_all, v_all = cache.write(self.layer_idx, k, v)      # [L, n_kv, d]
        L = k_all.shape[0]
        if T > 1 and L != T:
            # Prefill on top of existing cache needs an offset causal mask (see the
            # is_causal trap in the theory). Phase 3 implements it; refuse until then.
            raise NotImplementedError("multi-token forward on a non-empty cache (Phase 3)")

        # 5. GQA: give each query head its kv head. [L, 8, d] -> [L, 16, d].
        #    repeat_interleave keeps groups together: kv0, kv0, kv1, kv1, ...
        k_all = k_all.repeat_interleave(self.group_size, dim=1)
        v_all = v_all.repeat_interleave(self.group_size, dim=1)

        # 6. SDPA wants heads first: [heads, seq, d]. It computes
        #    softmax(q k^T / sqrt(d) + mask) v for every head in parallel.
        #    Prefill (T > 1, T == L): causal mask. Decode (T == 1): attend to everything.
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1), k_all.transpose(0, 1), v_all.transpose(0, 1),
            is_causal=T > 1,
        )                                                     # [16, T, d]

        # 7. Merge heads back into one 2048-dim vector per token, then o_proj maps
        #    the wide attention space back to the 1024-dim residual stream.
        out = out.transpose(0, 1).reshape(T, self.num_heads * self.head_dim)   # [T, 2048]
        return F.linear(out, self.o_w)                        # [T, H]
```

### Check yourself
- Why is K/V for past tokens safe to cache, but the hidden state `x` of past tokens isn't needed at all?
- QK-norm happens before RoPE. Write down a 2-dim example where swapping the order gives a different result.
- What would `repeat` (instead of `repeat_interleave`) do to the head grouping, and would anything crash?
- Compute the KV cache size for 8,192 tokens of Qwen3-0.6B in bf16.
- In chunked prefill, query 0 of a chunk starting at position 100 should see which keys? What does `is_causal=True` let it see?

---

## Brick 1.6: The full model

### Why this brick exists
Wire the pieces into the 28-layer network and load real weights into it.

### Theory

**The residual stream.** Picture each token's 1,024-dim vector as a stream flowing upward through the layers. Each sub-layer (attention, then MLP) *reads* the stream through a norm and *adds* its output back:

```text
x = embed[token_id]
for each of 28 layers:
    x = x + Attention( RMSNorm_1(x) )
    x = x + MLP( RMSNorm_2(x) )
logits = RMSNorm_final(x) @ embed.T        (tied head)
```

**Pre-norm vs post-norm.** Here the norm sits *before* each sub-layer and the raw `x` is carried forward unnormalised ("pre-norm"). The original Transformer and XLM-R/bge-m3 normalise *after* the addition ("post-norm"). With pre-norm the residual path is a clean identity from bottom to top, so gradients flow easily and deep models train stably. You'll implement post-norm for bge-m3 in Phase 4 and see the difference in code.

**The embedding lookup** `embed[token_ids]` picks rows of the `[151936, 1024]` table. It's mathematically a one-hot vector times the matrix, but it's done as indexing.

**The tied LM head.** Logits are `x @ embed.T`, a score for each of the 151,936 tokens: "how similar is the final hidden state to each token's embedding". As Brick 0.2 showed, this matmul reads the whole 155.6M-parameter table every step.

**Only the last position's logits matter for generation.** During a 500-token prefill we only need the next-token distribution after the last token. Slicing `x[-1:]` before the LM head avoids computing `500 × 151,936` logits we'd throw away. The parity test still asks for all positions (`all_logits=True`).

### Code: `omniserve/models/qwen3.py` (second part, append below `Attention`)

```python
class DecoderLayer:
    def __init__(self, cfg: ModelConfig, weights: dict, layer_idx: int, rope: RotaryEmbedding):
        p = f"model.layers.{layer_idx}"
        self.input_norm = RMSNorm(take(weights, f"{p}.input_layernorm.weight"), cfg.rms_norm_eps)
        self.attn = Attention(cfg, weights, f"{p}.self_attn", layer_idx, rope)
        self.post_attn_norm = RMSNorm(take(weights, f"{p}.post_attention_layernorm.weight"), cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(
            take(weights, f"{p}.mlp.gate_proj.weight"),
            take(weights, f"{p}.mlp.up_proj.weight"),
            take(weights, f"{p}.mlp.down_proj.weight"),
        )

    def __call__(self, x: torch.Tensor, positions: torch.Tensor, cache: ContiguousKVCache) -> torch.Tensor:
        # Pre-norm residual block: each sub-layer reads a normalised copy and ADDS to x.
        x = x + self.attn(self.input_norm(x), positions, cache)
        x = x + self.mlp(self.post_attn_norm(x))
        return x


class Qwen3Model:
    def __init__(self, cfg: ModelConfig, weights: dict[str, torch.Tensor], max_seq_len: int):
        self.cfg = cfg
        self.max_seq_len = max_seq_len
        self.embed_tokens = take(weights, "model.embed_tokens.weight")   # [V, H]

        # One RoPE table shared by every layer: angles depend only on position.
        self.rope = RotaryEmbedding(cfg.head_dim, max_seq_len, cfg.rope_theta)
        self.layers = [DecoderLayer(cfg, weights, i, self.rope) for i in range(cfg.num_layers)]
        self.norm = RMSNorm(take(weights, "model.norm.weight"), cfg.rms_norm_eps)

        if cfg.tie_word_embeddings:
            self.lm_head = self.embed_tokens          # same tensor object, no copy
            weights.pop("lm_head.weight", None)       # tied checkpoints may still store a duplicate
        else:
            self.lm_head = take(weights, "lm_head.weight")

        # Every tensor in the file must have been used. Leftovers mean a name we
        # never read -> some layer is silently running without its weights.
        if weights:
            raise ValueError(f"{len(weights)} unused checkpoint tensors, e.g. {sorted(weights)[:3]}")

    @torch.inference_mode()   # no autograd bookkeeping: faster and less memory
    def forward(
        self,
        input_ids: torch.Tensor,        # [T] int64
        positions: torch.Tensor,        # [T] int64, absolute positions of these tokens
        cache: ContiguousKVCache,
        all_logits: bool = False,
    ) -> torch.Tensor:
        if positions.max() >= self.max_seq_len:
            raise ValueError(f"position {int(positions.max())} exceeds max_seq_len {self.max_seq_len}")

        x = self.embed_tokens[input_ids]              # [T, H]  row lookup
        for layer in self.layers:
            x = layer(x, positions, cache)
        cache.advance(input_ids.shape[0])            # all layers have written: commit the tokens

        if not all_logits:
            x = x[-1:]                                # only the next-token prediction is needed
        return F.linear(self.norm(x), self.lm_head)   # [T or 1, V]


def load_qwen3(model_dir: str | Path, max_seq_len: int = 8192) -> Qwen3Model:
    cfg = load_model_config(model_dir)
    weights = load_weights(model_dir, torch.float32)
    # Never build a RoPE table longer than the model was trained for.
    return Qwen3Model(cfg, weights, min(max_seq_len, cfg.max_position_embeddings))
```

### Run it

```powershell
python -c "import torch; from omniserve.models.qwen3 import load_qwen3; from omniserve.kv_cache import ContiguousKVCache as C; m=load_qwen3('models/qwen3-0.6b'); c=C(m.cfg,16); print(m.forward(torch.tensor([9707]), torch.tensor([0]), c).shape)"
```

Expect `torch.Size([1, 151936])` and no "unused tensors" error.

### Check yourself
- In pre-norm, is the input to the final LM head normalised? Where does that happen?
- Why must `cache.advance` run after the loop over layers, not inside `Attention`?
- What breaks if you slice `x[-1:]` *before* the layer loop instead of after?

---

## Brick 1.7: Sampling and the generation loop

### Why this brick exists
Logits become text here. This is also the loop that Phase 3 turns into a scheduler.

### Theory

From logits `z` (one score per vocabulary token):

- **Greedy:** pick `argmax(z)`. Deterministic, and what parity tests use. (Qwen advises against greedy for real use because it can loop, but for proving correctness it's exactly what we want.)
- **Temperature τ:** `softmax(z / τ)`. `τ < 1` sharpens the distribution (more confident), `τ > 1` flattens it. Apply it before any filtering, because the filters act on the resulting distribution.
- **Top-k:** keep only the `k` highest logits and set the rest to `−∞`, which become probability 0 after softmax.
- **Top-p (nucleus):** sort tokens by probability and keep the smallest prefix whose total probability reaches `p`. Unlike top-k it adapts: when the model is confident a few tokens make up 0.95, and when it's unsure many do. Implementation: sort descending, cumulative sum, then remove a token if the probability mass **before** it already reaches `p`. The top token always survives, because the mass before it is 0.
- Then sample from `softmax` of what's left.

HF applies them in the order temperature → top-k → top-p. We do the same (bit-exact *sampling* parity with HF isn't a goal; greedy parity is).

**The loop:**

```text
prefill:  logits = forward(all prompt ids, positions 0..P-1)        # fills the cache
repeat:   token = sample(logits[-1])
          stop if token is EOS or we've generated max_new_tokens
          logits = forward([token], position = cache.length)        # one-token decode
```

The position of the new token equals `cache.length`, the number of tokens already stored.

**Streaming text safely.** One emoji or Devanagari character can be several bytes split across two tokens. Decoding a token list that ends mid-character produces the replacement character `�`. The CLI waits for the next token before printing in that case.

### Code: `omniserve/sampling.py`

```python
"""Turn a logits vector into one token id."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0     # 0.0 -> greedy
    top_k: int = 0               # 0 -> off
    top_p: float = 1.0           # 1.0 -> off
    seed: int | None = None


def sample_next(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None = None) -> int:
    # logits: [V] for one position.
    if params.temperature == 0.0:
        return int(torch.argmax(logits))

    logits = logits.float() / params.temperature

    if params.top_k > 0:
        k = min(params.top_k, logits.shape[-1])
        kth_largest = torch.topk(logits, k).values[-1]
        # Everything strictly below the k-th largest logit is removed (ties are kept).
        logits = logits.masked_fill(logits < kth_largest, float("-inf"))

    if params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        # Probability mass of all tokens ranked above this one.
        mass_before = torch.cumsum(probs, dim=-1) - probs
        sorted_logits = sorted_logits.masked_fill(mass_before > params.top_p, float("-inf"))
        # Undo the sort: put each filtered logit back at its token id.
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator))
```

### Code: `omniserve/generate.py`

```python
"""Single-sequence generation loop + a small CLI to chat with the model.

Usage:
    python -m omniserve.generate --model models/qwen3-0.6b --prompt "Why is the sky blue?"
    python -m omniserve.generate --model models/qwen3-0.6b --prompt "..." --think
"""
import argparse
import time
from typing import Callable

import torch

from omniserve.config import load_generation_defaults
from omniserve.kv_cache import ContiguousKVCache
from omniserve.models.qwen3 import Qwen3Model, load_qwen3
from omniserve.sampling import SamplingParams, sample_next
from omniserve.tokenizer import TextTokenizer


def generate(
    model: Qwen3Model,
    prompt_ids: list[int],
    params: SamplingParams,
    eos_ids: frozenset[int],
    on_token: Callable[[int], None] | None = None,
) -> list[int]:
    """Returns generated ids (including the EOS token if one was produced)."""
    total = len(prompt_ids) + params.max_new_tokens
    if total > model.max_seq_len:
        raise ValueError(f"prompt + max_new_tokens = {total} exceeds max_seq_len {model.max_seq_len}")

    cache = ContiguousKVCache(model.cfg, total)   # sized for exactly this request
    generator = torch.Generator().manual_seed(params.seed) if params.seed is not None else None

    # Prefill: the whole prompt in one forward pass, positions 0..P-1.
    logits = model.forward(torch.tensor(prompt_ids), torch.arange(len(prompt_ids)), cache)

    out: list[int] = []
    for _ in range(params.max_new_tokens):
        token = sample_next(logits[-1], params, generator)
        out.append(token)
        if on_token:
            on_token(token)
        # Stop on EOS, or when the budget is used up (no point computing logits we won't sample).
        if token in eos_ids or len(out) == params.max_new_tokens:
            break
        # Decode: only the new token goes in. Its position is the number of tokens
        # already cached, which is exactly cache.length.
        logits = model.forward(torch.tensor([token]), torch.tensor([cache.length]), cache)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--system", default=None)
    p.add_argument("--think", action="store_true", help="let Qwen3 reason in <think> before answering")
    p.add_argument("--raw", action="store_true", help="send the prompt as-is, no chat template")
    p.add_argument("--max-new-tokens", type=int, default=512)
    # None means "use the model's generation_config.json default".
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    tok = TextTokenizer(args.model)
    defaults = load_generation_defaults(args.model)

    t0 = time.perf_counter()
    model = load_qwen3(args.model)
    print(f"[loaded in {time.perf_counter() - t0:.1f}s]")

    if args.raw:
        text = args.prompt
    else:
        messages = ([{"role": "system", "content": args.system}] if args.system else [])
        messages.append({"role": "user", "content": args.prompt})
        # Thinking is off by default in this CLI: shorter answers, faster feedback.
        text = tok.apply_chat_template(messages, enable_thinking=args.think)
    prompt_ids = tok.encode(text)

    params = SamplingParams(
        max_new_tokens=args.max_new_tokens,
        temperature=defaults.temperature if args.temperature is None else args.temperature,
        top_k=defaults.top_k if args.top_k is None else args.top_k,
        top_p=defaults.top_p if args.top_p is None else args.top_p,
        seed=args.seed,
    )

    out_ids: list[int] = []
    printed = ""
    first_token_at = None

    def on_token(token: int) -> None:
        nonlocal printed, first_token_at
        if first_token_at is None:
            first_token_at = time.perf_counter()
        out_ids.append(token)
        # ponytail: re-decodes the whole output each token (O(n^2)); fine for a CLI.
        # Phase 5 does incremental detokenisation for the server.
        text_now = tok.decode(out_ids)
        if text_now.endswith("�"):
            return            # a multi-byte character is split across tokens; wait for the rest
        print(text_now[len(printed):], end="", flush=True)
        printed = text_now

    start = time.perf_counter()
    generate(model, prompt_ids, params, defaults.eos_token_ids, on_token)
    end = time.perf_counter()

    n = len(out_ids)
    ttft_ms = (first_token_at - start) * 1000
    decode_tok_s = (n - 1) / (end - first_token_at) if n > 1 else float("nan")
    print(f"\n[prompt {len(prompt_ids)} tok | generated {n} tok | TTFT {ttft_ms:.0f} ms | decode {decode_tok_s:.1f} tok/s]")


if __name__ == "__main__":
    main()
```

### Run it

```powershell
python -m omniserve.generate --model models/qwen3-0.6b --prompt "Explain the KV cache in three sentences."
```

```powershell
python -m omniserve.generate --model models/qwen3-0.6b --prompt "Explain the KV cache in three sentences." --think
```

```powershell
python -m omniserve.generate --model models/qwen3-0.6b --prompt "Explain the KV cache in three sentences." --raw
```

Compare the three: thinking off, thinking on (watch the `<think>` block), and no template at all. The last one is the silent failure from Brick 1.3, seen with your own eyes.

### Check yourself
- Why must top-p always keep at least one token? Point to the line that guarantees it.
- With temperature 0.5, does a token with logit 10 become more or less likely relative to one with logit 8? By what factor?
- Why does the decode call pass `cache.length` as the position, and what would happen if you passed 0?

---

## Brick 1.8: The parity test (the important one)

### Why this brick exists
"The output looks reasonable" is not correctness. A wrong RoPE layout, QK-norm after RoPE instead of before, or a mis-grouped GQA head all still produce fluent text, just a bit worse. The only proof is matching a trusted reference exactly.

### Theory

Three checks, from the cheapest failure to the strongest guarantee:

1. **Template + tokenization parity:** our rendered prompt string and its ids equal HF's, with thinking on and off. If this fails, everything after it is meaningless.
2. **Greedy generation parity:** 128 greedy tokens, **identical** to HF's. Greedy is deterministic, so any difference is a bug, or a near-tie where two logits are within floating-point noise. The test reports the position of the first divergence so you can tell which.
3. **Logit parity:** run one full sequence through both models and compare **every** position's logits. Max absolute error should be below `1e-3`. This is stricter than token parity: a slightly wrong layer can still produce the same argmax.

**Why exact match is achievable at all:** same fp32 weights (bf16 upcast is exact), same operation order in the sensitive spots (RMSNorm, QK-norm before RoPE, RoPE table), same algorithms. Remaining differences come from summation order inside matmul and attention kernels, which is around `1e-5` relative. If the logit check fails at `1e-3` but generation matches, look at *where* the error is largest (first layer? one position?) before loosening the tolerance. If you do loosen it, write down why.

**Why an end-to-end test and not unit tests per layer:** an error in any layer shows up in the final logits. When it fails, *then* you bisect: compare hidden states after layer 0, 1, 2… against HF using `output_hidden_states=True`. That's a debugging step, not a permanent test.

**Fitting in your RAM.** Two fp32 copies of Qwen3-0.6B plus activations need about 6 GB, and your laptop had only 2.7–6 GB free during Phase 0. So the test runs HF **first**, records everything the tests need (greedy tokens for each conversation, one set of all-position logits), **frees the HF model**, and only then loads ours. Peak memory is one model instead of two. The fixture order is enforced by making `our_model` depend on `reference`.

### Code: `tests/test_parity_qwen3.py`

```python
"""End-to-end parity: OmniServe's Qwen3 vs Hugging Face transformers (the reference).

Run from the repo root:   pytest tests/test_parity_qwen3.py -v
Model location override:  $env:OMNISERVE_QWEN3_DIR = "path\\to\\model"
"""
import gc
import os
from pathlib import Path

import pytest
import torch

MODEL_DIR = Path(os.environ.get("OMNISERVE_QWEN3_DIR", "models/qwen3-0.6b"))
if not (MODEL_DIR / "config.json").exists():
    pytest.skip(f"model not found at {MODEL_DIR} (see Brick 0.1)", allow_module_level=True)
transformers = pytest.importorskip("transformers")

from omniserve.config import load_generation_defaults  # noqa: E402
from omniserve.generate import generate  # noqa: E402
from omniserve.kv_cache import ContiguousKVCache  # noqa: E402
from omniserve.models.qwen3 import load_qwen3  # noqa: E402
from omniserve.sampling import SamplingParams  # noqa: E402
from omniserve.tokenizer import TextTokenizer  # noqa: E402

CONVERSATIONS = [
    [{"role": "user", "content": "Explain why the sky is blue in two sentences."}],
    [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "List three prime numbers greater than 100."},
    ],
    [{"role": "user", "content": "Write a haiku about CPU caches."}],
]
NEW_TOKENS = 128
LOGITS_SUFFIX = "The sky looks blue because"


def prompt_ids(tok: TextTokenizer, messages: list[dict]) -> list[int]:
    # Thinking off keeps answers short; parity is about the forward pass, not the mode.
    return tok.encode(tok.apply_chat_template(messages, enable_thinking=False))


@pytest.fixture(scope="module")
def our_tok():
    return TextTokenizer(MODEL_DIR)


@pytest.fixture(scope="module")
def hf_tok():
    return transformers.AutoTokenizer.from_pretrained(MODEL_DIR)


@pytest.fixture(scope="module")
def reference(our_tok):
    """Run the HF model ONCE for everything the tests need, then free it, so the two
    fp32 models (~2.4 GB each) are never in memory at the same time.
    The inputs come from OUR tokenizer; the template test separately proves our
    tokenizer matches HF's, so the inputs are the same either way."""
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()

    greedy = []
    with torch.inference_mode():
        for messages in CONVERSATIONS:
            ids = prompt_ids(our_tok, messages)
            input_ids = torch.tensor([ids])
            out = model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=NEW_TOKENS,
                # Override generation_config.json, which enables sampling.
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )
            greedy.append(out[0, len(ids):].tolist())

        logit_ids = prompt_ids(our_tok, CONVERSATIONS[0]) + our_tok.encode(LOGITS_SUFFIX)
        # .clone(): keep only the logits, not a view into memory owned by the model's outputs.
        logits = model(input_ids=torch.tensor([logit_ids])).logits[0].clone()

    del model
    gc.collect()   # release the ~2.4 GB before our model is loaded
    return {"greedy": greedy, "logit_ids": logit_ids, "logits": logits}


@pytest.fixture(scope="module")
def our_model(reference):
    # Depending on `reference` forces pytest to build (and free) the HF side first.
    return load_qwen3(MODEL_DIR)


@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("messages", CONVERSATIONS)
def test_chat_template_and_tokens_match(our_tok, hf_tok, messages, thinking):
    our_text = our_tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=thinking)
    hf_text = hf_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    assert our_text == hf_text
    assert our_tok.encode(our_text) == hf_tok.encode(hf_text, add_special_tokens=False)


@pytest.mark.parametrize("case", range(len(CONVERSATIONS)))
def test_greedy_generation_is_token_identical(reference, our_model, our_tok, case):
    ids = prompt_ids(our_tok, CONVERSATIONS[case])
    eos = load_generation_defaults(MODEL_DIR).eos_token_ids
    our_ids = generate(our_model, ids, SamplingParams(max_new_tokens=NEW_TOKENS, temperature=0.0), eos)
    hf_ids = reference["greedy"][case]

    first_diff = next((i for i, (a, b) in enumerate(zip(our_ids, hf_ids)) if a != b), None)
    assert our_ids == hf_ids, (
        f"first divergence at generated token {first_diff} "
        f"(lengths: ours={len(our_ids)}, hf={len(hf_ids)})"
    )


def test_all_position_logits_match(reference, our_model):
    ids = reference["logit_ids"]
    cache = ContiguousKVCache(our_model.cfg, len(ids))
    our_logits = our_model.forward(torch.tensor(ids), torch.arange(len(ids)), cache, all_logits=True)

    err = (our_logits - reference["logits"]).abs()
    worst_pos = int(err.max(dim=-1).values.argmax())
    assert err.max().item() < 1e-3, f"max |logit diff| = {err.max().item():.2e} at position {worst_pos}"
```

### Run it

```powershell
pytest tests/test_parity_qwen3.py -v
```

Peak memory is about 3–3.5 GB (one fp32 model plus activations). It takes a few minutes, mostly HF's three 128-token greedy generations at ~5 tok/s.

**If it fails, debug in this order:** template test → logit test (find the worst position; then load HF yourself and compare `model(..., output_hidden_states=True).hidden_states[i]` with your hidden state after layer `i` to find the first bad layer) → generation test. The usual culprits:
- QK-norm missing or applied after RoPE.
- RoPE layout or angle dtype.
- `repeat` vs `repeat_interleave`.
- `head_dim` derived instead of read from config.
- RMSNorm operation order.

### Check yourself
- Why can generation match while logits fail the tolerance? Why can logits pass while generation fails?
- Why compare against HF at fp32 and not bf16?
- The reference inputs come from *our* tokenizer. Why doesn't that weaken the test?

---

## Brick 1.9: Benchmark against the baseline

### Why this brick exists
Close the loop with Phase 0: same harness, same 4 threads, so the numbers compare directly with `docs/BENCHMARKS_AND_ANALYSIS.md`.

### Theory: what to expect on your machine, and why

Your Phase 0 numbers for fp32 decode:
- **HF: 5.59 tok/s** at short context, which is 13.3 GB/s of weight traffic.
- **PyTorch GEMV ceiling: ~7.5 tok/s** (18 GB/s ÷ 2.38 GB per token).

Your engine runs the same PyTorch matmuls on the same 2.38 GB of fp32 weights, so expect **5–7 tok/s**: about HF's speed, possibly a bit better, and below 7.5. Things that move it:

- **Python and dispatch overhead.** One decode step runs about 28 layers × ~19 PyTorch ops ≈ 530 op calls. At roughly 5–20 µs of framework overhead each, that's 3–10 ms per token. Next to ~180 ms per token in fp32 it's noise. At int4 speeds (~20 ms per token) it would be a quarter of the time, so remember this for Phase 6.
- **Abstraction layers** HF has (hooks, cache classes, generation-config checks) that we don't.
- **At long context, the GQA expansion: a prediction to test.** `repeat_interleave` *copies* the cached K and V from 8 heads to 16 every step. At 4,096 tokens that's `[4096, 8, 128]` fp32 = 16 MB each for K and V, expanded to 32 MB each, in every one of 28 layers: roughly **1.8 GB of extra copying per token**, more than the model's weights. So predict that your TPOT at 4,096 will be **worse than HF's 2.15 tok/s**, then measure it.

**The experiment (do it after measuring).** PyTorch's SDPA can share KV heads without copying. Replace step 5 of `Attention.__call__` (the two `repeat_interleave` lines) and pass `enable_gqa=True` to SDPA:

```python
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1), k_all.transpose(0, 1), v_all.transpose(0, 1),
            is_causal=T > 1,
            enable_gqa=True,   # 16 query heads read the 8 KV heads directly, no copy
        )
```

Re-run the parity test (it must still pass), then the benchmark. Record both numbers in the results doc. That before/after, explained in bytes, is exactly the kind of evidence the write-up needs. Keep whichever version wins, but understand why.

### Code: `bench/bench_omniserve_decoder.py`

```python
"""OmniServe decode speed, measured with the same harness as the HF baseline.

Usage (from the repo root):
    python -m bench.bench_omniserve_decoder --model ./models/qwen3-0.6b --threads 4
"""
import argparse

import torch

from bench.common_timing import peak_rss_mb, save_results, time_decode
from omniserve.kv_cache import ContiguousKVCache
from omniserve.models.qwen3 import load_qwen3


class OmniRunner:
    def __init__(self, model, max_tokens: int):
        self.model = model
        self.cache = ContiguousKVCache(model.cfg, max_tokens)   # reused across repeats

    def prefill(self, ids: torch.Tensor) -> int:
        self.cache.reset()            # fresh sequence for every repeat
        logits = self.model.forward(ids, torch.arange(len(ids)), self.cache)
        return int(logits[-1].argmax())

    def step(self, tok: int) -> int:
        logits = self.model.forward(torch.tensor([tok]), torch.tensor([self.cache.length]), self.cache)
        return int(logits[-1].argmax())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, required=True, help="use the same count as Phase 0 (4)")
    p.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 1024, 4096])
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--tag", default="", help="suffix for the result file, e.g. 'gqa' for the experiment")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = load_qwen3(args.model)
    runner = OmniRunner(model, max(args.prompt_lens) + args.new_tokens)

    rows = []
    for L in args.prompt_lens:
        row = time_decode(runner.prefill, runner.step, L, args.new_tokens, model.cfg.vocab_size)
        print(row)
        rows.append(row)

    suffix = f"_{args.tag}" if args.tag else ""
    save_results(f"omniserve_decoder_float32_t{args.threads}{suffix}", {
        "engine": "omniserve-phase1",
        "dtype": "float32",
        "threads": args.threads,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "rows": rows,
    })


if __name__ == "__main__":
    main()
```

### Run it

```powershell
python -m bench.bench_omniserve_decoder --model ./models/qwen3-0.6b --threads 4
```

After the `enable_gqa` change:

```powershell
python -m bench.bench_omniserve_decoder --model ./models/qwen3-0.6b --threads 4 --tag gqa
```

Add the rows to section 3 of `docs/BENCHMARKS_AND_ANALYSIS.md`, then write three sentences: the gap to the 7.5 tok/s ceiling, the long-context slowdown compared with HF, and what the GQA experiment showed. Don't optimise anything else yet; Phase 6 is where you profile.

### Check yourself
- Your decode is 5 tok/s and the PyTorch-GEMV ceiling is 7.5. Where could the missing third be going? Name two candidates you could check with a profiler.
- Compute how many bytes `repeat_interleave` copies per decode step at 1,024 tokens of context. At what context length does that copy exceed the weight traffic?
- HF's TTFT went from 1.1 s at 128 tokens to 52 s at 4,096: 47× slower for 32× more tokens. Which part of the model grows faster than linearly?

---

## Phase 1 done when
- [ ] `pytest tests/test_parity_qwen3.py` passes (or any loosened tolerance is written down with its reason).
- [ ] The CLI chats coherently with greedy and sampled decoding, thinking on and off.
- [ ] The results doc has your Phase 1 decode/TTFT numbers next to the baselines, with a short explanation.
- [ ] You can answer every "Check yourself" question without notes.
