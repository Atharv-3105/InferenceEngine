# Phase 0: Baselines and Harness

**Goal of the phase:** before writing any engine code, measure (a) the most your hardware can do and (b) what existing tools already get out of it. Every number OmniServe produces later is compared with these.

**Models used in Phase 0:**

| Role | Model | Size |
| :--- | :--- | :--- |
| Chat | `Qwen/Qwen3-0.6B` | 596M params |
| Embeddings | `BAAI/bge-m3` (dense) | 568M params |
| Reranker | `BAAI/bge-reranker-v2-m3` | 568M params |

(Qwen3-Embedding-0.6B, the second embedding family, isn't needed until Phase 4.)

**Repo layout assumed in all bricks:** the repo root is `C:\ProjectMain\inferenceEngine`:

```text
inferenceEngine/
├── pyproject.toml
├── omniserve/          # the engine package (empty until Phase 1)
├── bench/              # benchmark scripts
├── tests/
├── docs/
├── models/             # downloaded checkpoints (git-ignored)
└── plan/
```

---

## Brick 0.1: Skeleton, environment, models

### Why this brick exists
You need an environment you can rebuild exactly, and you need to know what you're loading before you write a loader.

### Theory: what is inside a Hugging Face model folder

| File | What it holds | Who reads it in OmniServe |
| :--- | :--- | :--- |
| `config.json` | Architecture name and every hyperparameter: layer count, hidden size, head counts, RoPE base and so on | `config.py` (Brick 1.1) |
| `model.safetensors` | The weights: a small JSON header followed by raw tensor bytes | `loader.py` (Brick 1.2) |
| `pytorch_model.bin` | The same weights in the older pickle format, which can run code when loaded. Some repos (possibly bge-m3) still ship only this | Converted once to safetensors in Phase 4 |
| `tokenizer.json` | The full tokenizer: vocabulary, merges/unigram model, pre-tokenizer rules, special tokens | `tokenizer.py` (Brick 1.3) |
| `tokenizer_config.json` | Which tokens are BOS/EOS/PAD, and (for chat models) the **chat template**. Qwen3's template also controls "thinking mode" | `tokenizer.py` |
| `generation_config.json` | Default sampling settings and the **EOS token ids that stop generation** | `config.py` |
| `modules.json`, `1_Pooling/config.json` | sentence-transformers files: how to turn one vector per token into one vector per text (CLS, mean or last-token pooling; normalise or not) | `pooling.py` (Phase 4) |
| `sentence_bert_config.json`, `config_sentence_transformers.json` | Max sequence length; query/document prompts for embedders that need instructions | Phase 4 |
| `vocab.json`, `merges.txt`, `sentencepiece.bpe.model` | Older, split-out tokenizer formats | Ignored; `tokenizer.json` already contains them |

**Why the CPU-only torch wheel:** a plain `pip install torch` on Linux pulls in gigabytes of CUDA libraries you'll never use. The CPU wheel is smaller and makes "no GPU" an explicit choice.

**Why pin versions:** your benchmark numbers mean nothing if PyTorch changes underneath you between Phase 1 and Phase 7. Pin once, record the versions in the results doc, and only upgrade on purpose. For Qwen3, `transformers` must be **4.51 or newer**; older versions don't know `Qwen3ForCausalLM`.

### Code

`pyproject.toml`:

```toml
[project]
name = "omniserve"
version = "0.1.0"
requires-python = ">=3.11"
# Runtime dependencies: only what the engine itself imports.
# FastAPI/uvicorn/prometheus are added in Phase 5, when the server exists.
dependencies = [
    "torch",
    "safetensors",
    "tokenizers",
    "jinja2",
    "numpy",
]

[project.optional-dependencies]
# Reference implementations and tooling. The engine must NEVER import these;
# they exist only so tests and benchmarks can compare against them.
dev = [
    "pytest",
    "transformers>=4.51",      # first version with Qwen3 support
    "sentence-transformers",
    "psutil",
    "huggingface_hub",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["omniserve*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`.gitignore`:

```text
models/
.venv/
__pycache__/
bench/results/
*.egg-info/
```

### Run it (from `C:\ProjectMain\inferenceEngine`)

Create the folders and the package marker:

```powershell
New-Item -ItemType Directory -Force omniserve, bench, tests, docs, models
```

```powershell
New-Item -ItemType File omniserve\__init__.py
```

Create the venv and install. Install the CPU torch wheel **first**, so the `pip install -e` step doesn't pull a CUDA build:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -e ".[dev]"
```

```powershell
"--extra-index-url https://download.pytorch.org/whl/cpu" | Out-File -Encoding ascii requirements.lock
pip freeze --exclude-editable | Out-File -Encoding ascii -Append requirements.lock
```

Two details here are easy to get wrong:
- **Don't use `pip freeze > requirements.lock` in Windows PowerShell.** There, `>` writes UTF-16. Git then treats the file as binary, so `git diff` shows nothing useful. `Out-File -Encoding ascii` writes plain text.
- **`--exclude-editable`** leaves out the `-e c:\...\inferenceengine` line. That line is an absolute path to your own machine, and it breaks the lock everywhere else. The first line is there because the lock pins `torch==X+cpu`, which exists only on PyTorch's CPU index. Without it, `pip install -r requirements.lock` can't find torch.

You have Python 3.14 installed. If any package has no wheel for it yet, delete `.venv` and recreate it with Python 3.12.

Download the models. Before downloading bge-m3, open its **Files** tab on huggingface.co: it carries extras we don't need (an `onnx/` folder, images, ColBERT and sparse heads). If it has a `model.safetensors`, also exclude `pytorch_model.bin` so you don't download the weights twice.

```powershell
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b
```

```powershell
hf download BAAI/bge-m3 --local-dir models/bge-m3 --exclude "onnx/*" "imgs/*" "colbert_linear.pt" "sparse_linear.pt"
```

```powershell
hf download BAAI/bge-reranker-v2-m3 --local-dir models/bge-reranker-v2-m3
```

Expect roughly 1.2–1.5 GB for Qwen3 and about 2.3 GB for each of the other two. (On older `huggingface_hub` versions the command is `huggingface-cli download`.)

Open `models/qwen3-0.6b/config.json` and `models/bge-m3/config.json` side by side. Notice two things now; Brick 1.1 and Phase 4 explain them:
- Qwen3 has `head_dim` 128 × 16 heads = 2048, but `hidden_size` is 1024.
- bge-m3 has `max_position_embeddings` 8194, not 8192.

### Check yourself
- Which file tells the engine when to stop generating?
- Which file tells the engine how to turn bge-m3's per-token vectors into one sentence vector?
- Why does `requirements.lock` matter for a benchmark project in particular?

---

## Brick 0.2: Memory bandwidth and the roofline

### Why this brick exists
This brick explains most of the CPU-inference results you'll see in this project. Once you've measured your machine's bandwidth, you can predict the best decode speed **any** engine can reach on it.

### Theory

**What a decode step does.** Generating one token means running the whole network on **one** input vector. Every weight matrix is multiplied by a single vector, which is a GEMV (matrix × vector). For a weight matrix `W` with shape `[out, in]`:

- Work: `out × in` multiply-adds = `2 × out × in` FLOPs.
- Data: every element of `W` must be read from memory once: `out × in × bytes_per_weight` bytes.

So each weight is fetched from RAM, used for **one** multiply-add, and not used again until the next token. The ratio of work to data is called **arithmetic intensity**:

```text
intensity = FLOPs / bytes = (2 × out × in) / (out × in × 4 bytes)   (fp32)
          = 0.5 FLOP per byte
```

**What the CPU can do.** Take a typical 8-core laptop CPU with AVX2 and FMA, as an example. Use your own numbers:

```text
peak compute ≈ 8 cores × 2 FMA units × 8 fp32 lanes × 2 FLOPs × 3.0 GHz ≈ 768 GFLOP/s
peak memory  ≈ dual-channel DDR4-3200 = 2 × 25.6 GB/s ≈ 51 GB/s theoretical, ~35–45 GB/s achievable
```

**The roofline.** Achievable FLOP/s = `min(peak_compute, intensity × bandwidth)`. The crossover ("ridge point") is `768 / 40 ≈ 19 FLOP/byte`. Anything with intensity below 19 is **memory-bound**: the cores sit waiting for data.

Decode at 0.5 FLOP/byte is about 40× below the ridge. **Decode speed is set by how many bytes must be streamed from RAM per token**:

```text
max decode tokens/s ≈ achievable_bandwidth / bytes_read_per_token
bytes_read_per_token = weight bytes + KV-cache bytes for the current context
```

**Weights.** Qwen3-0.6B has 596M parameters. At short context, weights are nearly all the traffic:

| Weights stored as | Bytes per token | Ceiling at 40 GB/s |
| :--- | :--- | :--- |
| fp32 | 596M × 4 = 2.38 GB | ~17 tok/s |
| bf16 | 1.19 GB | ~34 tok/s |
| int8 | 0.60 GB (+ scales) | ~67 tok/s |
| int4 | 0.32 GB (+ scales) | ~126 tok/s |

**KV cache: Qwen3-specific and important.** Every decode step also reads the keys and values of every previous token, in every layer:

```text
KV bytes per cached token = layers × 2 (K and V) × kv_heads × head_dim × bytes
                          = 28 × 2 × 8 × 128 × 4 (fp32) = 229,376 bytes ≈ 224 KB
```

At a 4,096-token context that's about **0.92 GB of KV read per step, on top of 2.38 GB of weights**, roughly 39% more traffic. Decode slows down as the conversation grows. (For comparison, Qwen2.5-0.5B needs only 24 KB per token: 2 KV heads of 64 dims instead of 8 of 128.) This matters in Phase 3 (KV memory fills up for real) and Phase 6 (an attention kernel may be worth more than a GEMV kernel at long context).

**A subtle point: the embedding table.** Looking up a token embedding reads one row (1,024 numbers), not the whole table. But Qwen3-0.6B **ties** its output head to the embedding table. Producing logits multiplies the final hidden state by the *entire* 151,936 × 1,024 table: 155.6M parameters, about 26% of the model, read on every token. So all 596M parameters really are read per token.

**Why this matters for later phases:**
- **Quantisation (Phases 4/6)** speeds up decode because it cuts bytes, not because INT8 maths is faster.
- **Batching (Phase 3)**: with B sequences decoding together, each weight read from RAM is used B times, so weight intensity becomes `0.5 × B`. Throughput rises almost for free until B approaches the ridge. The catch: **KV reads are not shared**, because each sequence has its own cache. With Qwen3's large KV, long-context batches hit this limit sooner.
- **Prefill** processes T prompt tokens at once (matrix × matrix, a GEMM), so intensity is about `0.5 × T`: a 512-token prefill is compute-bound. Encoder batches (bge-m3, the reranker) are the same kind of work, and Brick 0.4 measures them against the *compute* roof instead.

**How to measure bandwidth.** Copy a large array (much bigger than L3 cache, so it must come from RAM) and time it. A copy reads N bytes and writes N bytes. The STREAM benchmark convention counts `2N` bytes moved. (In reality the CPU may first *read* the destination cache line before overwriting it, called "write-allocate", so real traffic can be 3N. We use 2N because that's what everyone quotes.) We also time an "add" (`c = a + b`): 2 reads + 1 write = 3N bytes. That's closer to a GEMV, which mostly reads.

### Code

`bench/membw.py`:

```python
"""Measure achievable memory bandwidth and print the decode roofline for a model.

Usage:
    python bench/membw.py --threads 8
    python bench/membw.py --context 4096      # include KV-cache reads at 4K context
"""
import argparse
import statistics
import time

import torch

# Qwen3-0.6B defaults. Change these for other models.
QWEN3_PARAMS = 596e6
# layers * 2 (K and V) * kv_heads * head_dim * 4 bytes (fp32 cache)
QWEN3_KV_BYTES_PER_TOKEN = 28 * 2 * 8 * 128 * 4      # = 229,376


def measure_bandwidth(size_mb: int, repeats: int) -> dict[str, float]:
    n = size_mb * 1024 * 1024 // 4          # number of fp32 elements in each array
    a = torch.ones(n)
    b = torch.ones(n)
    c = torch.empty(n)

    # Warm-up: the first touch of freshly allocated memory triggers page faults
    # (the OS mapping physical pages). We don't want to time that.
    c.copy_(a)
    torch.add(a, b, out=c)

    copy_times, add_times = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c.copy_(a)                           # read a, write c   -> 2 * n * 4 bytes
        copy_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        torch.add(a, b, out=c)               # read a, read b, write c -> 3 * n * 4 bytes
        add_times.append(time.perf_counter() - t0)

    # Median, not min/mean: min is a lucky run, mean is skewed by one slow run.
    copy_gbs = (2 * n * 4) / statistics.median(copy_times) / 1e9
    add_gbs = (3 * n * 4) / statistics.median(add_times) / 1e9
    return {"copy_GBps": copy_gbs, "add_GBps": add_gbs}


def print_roofline(params: float, bandwidth_gbs: float, context: int, kv_bytes_per_token: int) -> None:
    # Bytes per weight for each storage format. INT8/INT4 carry scales too:
    # one fp32 scale per output row (int8 per-channel) or per 128 weights (int4 group-wise).
    formats = {
        "fp32": 4.0,
        "bf16": 2.0,
        "int8 (per-channel)": 1.0,           # row scales are negligible
        "int4 (group 128)": 0.5 + 4 / 128,   # 4 bits + one fp32 scale per 128 weights
    }
    # Every decode step also reads K and V of all `context` previous tokens.
    # The KV cache stays fp32 regardless of weight format (weight-only quantisation).
    kv_gb = context * kv_bytes_per_token / 1e9
    print(f"\nDecode ceiling: {params / 1e6:.0f}M params, context {context} "
          f"(KV {kv_gb:.2f} GB/step), bandwidth {bandwidth_gbs:.1f} GB/s")
    for name, bytes_per_w in formats.items():
        gb_per_token = params * bytes_per_w / 1e9 + kv_gb
        print(f"  {name:20s} {gb_per_token:6.2f} GB/token -> max {bandwidth_gbs / gb_per_token:6.1f} tok/s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--size-mb", type=int, default=1024, help="per array; must be far larger than L3 cache")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--params", type=float, default=QWEN3_PARAMS)
    p.add_argument("--context", type=int, default=0, help="tokens already in the KV cache")
    p.add_argument("--kv-bytes-per-token", type=int, default=QWEN3_KV_BYTES_PER_TOKEN)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    r = measure_bandwidth(args.size_mb, args.repeats)
    print(f"threads={args.threads}  copy={r['copy_GBps']:.1f} GB/s  add={r['add_GBps']:.1f} GB/s")
    # Use the add figure for the roofline: decode is read-heavy like add.
    print_roofline(args.params, r["add_GBps"], args.context, args.kv_bytes_per_token)


if __name__ == "__main__":
    main()
```

The default uses three 1 GB arrays (~3 GB of free RAM). Pass `--size-mb 512` if you're short.

### Run it

```powershell
python bench/membw.py --threads 1
```

```powershell
python bench/membw.py
```

```powershell
python bench/membw.py --context 4096
```

Compare the 1-thread and all-threads numbers. One core usually can't saturate the memory bus, which is why decode benefits from multiple threads even though it's memory-bound. Compare context 0 with 4096: that difference is the KV cache's share of the traffic.

Look up your RAM speed and channels (Task Manager → Performance → Memory) and compute the theoretical bandwidth. Expect to measure 60–80% of it. Save both numbers for Brick 0.5.

### Check yourself
- Why is decode memory-bound but a 512-token prefill compute-bound? Answer with intensity numbers.
- Your machine measures 30 GB/s. What's the best fp32 decode speed any engine could reach on Qwen3-0.6B at short context? What about int4?
- At 4K context with int4 weights, what fraction of the bytes per step is KV cache? What does that say about where to optimise next?
- Why does batching 8 sequences make weight reads 8× more efficient, but not KV reads?

---

## Brick 0.3: Decoder timing harness + Hugging Face baseline

### Why this brick exists
You need one timing function that every engine (HF now, OmniServe later) is measured with, so comparisons are fair.

### Theory

Generation has two phases with different costs (see Brick 0.2):

- **TTFT (time to first token)**: the prefill. It runs the whole prompt through the model and produces the first output token. It grows with prompt length and is compute-bound.
- **TPOT (time per output token)**: one decode step. It's memory-bound and, for Qwen3, creeps up as the context grows (KV reads). `1000 / TPOT_ms` = decode tokens/s.

A user feels TTFT as "how long until it starts typing" and TPOT as "how fast it types".

**Timing traps:**
- **Warm-up:** the first run pays one-off costs (allocations, page faults, oneDNN choosing kernels). Run once and throw the result away.
- **Prompt content:** for *timing*, the token values don't matter, only the count. Random token ids give exact control of length. Thinking mode is irrelevant here, since no chat template is involved.
- **Wasted work in the baseline:** by default HF computes logits for *every* prompt position during prefill (`T × 151,936` outputs), but generation only needs the last one. Recent `transformers` accept `logits_to_keep=1`. We pass it so the baseline isn't handicapped. Fair comparisons cut both ways.
- **Median, not mean:** one hiccup (an OS interrupt) shouldn't move the result.

**Design:** the harness takes two callables, `prefill(ids) -> next_token` and `step(token) -> next_token`. Any engine that can provide those two functions can be benchmarked. HF gets a small adapter now; OmniServe gets one in Brick 1.9.

### Code

`bench/common.py`:

```python
"""Shared benchmark helpers. Engine-agnostic: engines plug in via callables."""
import json
import random
import statistics
import time
from pathlib import Path
from typing import Callable

import psutil
import torch

RESULTS_DIR = Path(__file__).parent / "results"

WORDS = (
    "inference engine memory bandwidth cache token batch latency throughput "
    "model weight tensor kernel thread scheduler request prefix decode prefill"
).split()


def make_texts(n: int, seed: int = 0) -> list[str]:
    """Texts with a realistic spread of lengths: many short, some long.
    Exponential with mean ~40 words, clipped to [3, 250]."""
    rng = random.Random(seed)
    texts = []
    for _ in range(n):
        length = min(250, max(3, int(rng.expovariate(1 / 40))))
        texts.append(" ".join(rng.choice(WORDS) for _ in range(length)))
    return texts


def time_decode(
    prefill: Callable[[torch.Tensor], int],   # prompt ids [T] -> first generated token
    step: Callable[[int], int],                # previous token -> next token (uses engine's KV cache)
    prompt_len: int,
    new_tokens: int,
    vocab_size: int,
    repeats: int = 3,
) -> dict:
    """Measure TTFT and TPOT. Each repeat must start fresh: `prefill` is expected to
    reset the engine's cache, so repeats don't see each other's KV state."""
    g = torch.Generator().manual_seed(0)
    ttfts, tpots = [], []

    for r in range(repeats + 1):               # +1 because run 0 is warm-up and discarded
        ids = torch.randint(0, vocab_size, (prompt_len,), generator=g)

        t0 = time.perf_counter()
        tok = prefill(ids)
        ttft = time.perf_counter() - t0

        step_times = []
        for _ in range(new_tokens):
            t0 = time.perf_counter()
            tok = step(tok)
            step_times.append(time.perf_counter() - t0)

        if r > 0:
            ttfts.append(ttft)
            tpots.append(statistics.median(step_times))

    tpot_ms = statistics.median(tpots) * 1000
    return {
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "ttft_ms": round(statistics.median(ttfts) * 1000, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tok_s": round(1000 / tpot_ms, 2),
    }


def peak_rss_mb() -> float:
    """Highest resident memory this process has used so far, in MB.
    Windows exposes it as `peak_wset`; Linux via getrusage (reported in KB)."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        import resource  # Unix only, so imported lazily
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return peak / 1e6


def save_results(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path
```

`bench/bench_hf_decoder.py`:

```python
"""Baseline: Hugging Face transformers decode speed on CPU.

Usage (from bench/):
    python bench_hf_decoder.py --model ../models/qwen3-0.6b --threads 8
"""
import argparse

import torch
from transformers import AutoModelForCausalLM

from common import peak_rss_mb, save_results, time_decode


class HFRunner:
    """Adapts an HF model to the (prefill, step) interface of time_decode."""

    def __init__(self, model):
        self.model = model
        self.past = None  # HF's KV cache object, replaced on every prefill

    @torch.inference_mode()
    def prefill(self, ids: torch.Tensor) -> int:
        # ids[None] adds the batch dimension HF expects: [T] -> [1, T].
        # logits_to_keep=1: only compute logits for the last position (fair baseline).
        out = self.model(input_ids=ids[None], use_cache=True, logits_to_keep=1)
        self.past = out.past_key_values        # fresh cache: repeats don't leak state
        return int(out.logits[0, -1].argmax())

    @torch.inference_mode()
    def step(self, tok: int) -> int:
        out = self.model(
            input_ids=torch.tensor([[tok]]),
            past_key_values=self.past,
            use_cache=True,
        )
        self.past = out.past_key_values
        return int(out.logits[0, -1].argmax())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 1024, 4096])
    p.add_argument("--new-tokens", type=int, default=64)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.eval()
    runner = HFRunner(model)

    rows = []
    for L in args.prompt_lens:
        row = time_decode(runner.prefill, runner.step, L, args.new_tokens, model.config.vocab_size)
        print(row)
        rows.append(row)

    save_results(f"hf_decoder_{args.dtype}_t{args.threads}", {
        "engine": "transformers",
        "dtype": args.dtype,
        "threads": args.threads,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "rows": rows,
    })


if __name__ == "__main__":
    main()
```

### Run it

Run from the `bench/` folder so `from common import ...` resolves. The 4,096-token row takes a while on CPU:

```powershell
cd bench; python bench_hf_decoder.py --model ../models/qwen3-0.6b; cd ..
```

Compare `decode_tok_s` with your roofline ceiling from Brick 0.2: context 0 for the 128 row, `--context 4096` for the 4,096 row. HF typically reaches a fraction of the ceiling. Write down your guess about why; you'll test it with a profiler in Phase 6.

### Check yourself
- Why does TTFT grow with prompt length? Why does Qwen3's TPOT also grow, but much more slowly?
- What would go wrong if `prefill` didn't replace `self.past`?
- Why is `logits_to_keep=1` a fairness fix and not a cheat?

---

## Brick 0.4: Embedding and reranker baselines (sentence-transformers)

### Why this brick exists
The encoder side needs its own baselines: throughput and memory for bge-m3 (embeddings) and bge-reranker-v2-m3 (scoring).

### Theory

**Encoders are compute-bound, the opposite of decode.** An encoder runs **one** forward pass over all tokens of all texts in a batch: a batch of 32 texts of ~300 tokens is about 10,000 tokens multiplied by every weight matrix at once. Each weight read from RAM is reused thousands of times, so intensity is far above the ridge point. The roof that matters is **FLOP/s**, not bandwidth.

**FLOPs per token for bge-m3.** It has 568M parameters, but 256M of them are the embedding table (250,002 tokens × 1,024: XLM-R's vocabulary covers 100+ languages), which is only *looked up*, not multiplied. The other ~300M (24 layers of attention + MLP) each cost one multiply-add per token:

```text
linear layers:  2 × ~300M                          ≈ 0.6 GFLOP per token
attention:      ≈ 4 × L × 1024 × 24 layers per token  (L = sequence length)
                 L = 512  → ~0.05 GFLOP (small)
                 L = 8192 → ~0.8 GFLOP  (bigger than the linear layers!)
```

At around 300–500 GFLOP/s achievable fp32 on an 8-core laptop CPU, that's roughly **500–800 tokens/s**, so a 300-token chunk takes about half a second. Plan your benchmark sizes around that. And note the attention row: at bge-m3's maximum of 8,192 tokens, attention (which grows with `L²` per sequence) costs more than all the linear layers. The Phase 4 batcher has to account for that.

**Padding waste.** A batch is a rectangle `[batch, max_len_in_batch]`. Batch a 10-token text with a 300-token one and the short one is padded to 300: 290 positions of useless compute. Sorting inputs by length before batching keeps lengths within a batch similar, so padding stays small.

**Honesty point:** `SentenceTransformer.encode` *already* sorts by length internally. The baseline isn't naive, so OmniServe can't claim a win just for sorting. Its advantages must come from somewhere else (a token budget instead of a fixed batch size, int8 compute, scheduling). Knowing your baseline's tricks is what keeps a benchmark honest.

**The reranker is more expensive per item.** A cross-encoder reads the query and the document *together* as one sequence, so every (query, document) pair is a full forward pass over `len(query) + len(doc)` tokens. Reranking 100 candidates for one query is 100 forward passes. That's why rerankers only re-score a short list that a cheap embedding search already retrieved.

**Peak RSS** (resident set size) is the most physical RAM the process ever used. On Windows psutil calls it `peak_wset`. Run each benchmark in its own process so runs don't contaminate each other's peak.

### Code

`bench/bench_st_encoder.py`:

```python
"""Baseline: sentence-transformers embedding throughput on CPU (bge-m3).

Usage (from bench/):
    python bench_st_encoder.py --model ../models/bge-m3
"""
import argparse
import time

import torch
from sentence_transformers import SentenceTransformer

from common import make_texts, peak_rss_mb, save_results


def non_embedding_params(st_model: SentenceTransformer) -> int:
    """Parameters that are multiplied per token (everything except lookup tables).
    For BERT/XLM-R, the lookup tables live under `.embeddings`."""
    hf_model = st_model[0].auto_model
    total = sum(p.numel() for p in hf_model.parameters())
    lookup = sum(p.numel() for p in hf_model.embeddings.parameters())
    return total - lookup


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = SentenceTransformer(args.model, device="cpu")
    texts = make_texts(args.n)

    # Count real tokens (after truncation to the model's max length) so we can report
    # tokens/s and achieved GFLOP/s, not just texts/s (texts vary in length).
    max_len = model.max_seq_length
    n_tokens = sum(min(len(ids), max_len) for ids in model.tokenizer(texts)["input_ids"])
    flops_per_token = 2 * non_embedding_params(model)   # linear layers only; attention is small at these lengths

    model.encode(texts[:16], batch_size=8)  # warm-up

    rows = []
    for bs in args.batch_sizes:
        t0 = time.perf_counter()
        model.encode(texts, batch_size=bs)
        dt = time.perf_counter() - t0
        row = {
            "batch_size": bs,
            "texts_per_s": round(args.n / dt, 2),
            "tokens_per_s": round(n_tokens / dt, 1),
            "achieved_gflops": round(n_tokens * flops_per_token / dt / 1e9, 1),
        }
        print(row)
        rows.append(row)

    save_results(f"st_encoder_t{args.threads}", {
        "engine": "sentence-transformers",
        "model": args.model,
        "threads": args.threads,
        "n_texts": args.n,
        "n_tokens": n_tokens,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "rows": rows,
    })


if __name__ == "__main__":
    main()
```

`bench/bench_st_reranker.py`:

```python
"""Baseline: sentence-transformers CrossEncoder throughput on CPU (bge-reranker-v2-m3).

Usage (from bench/):
    python bench_st_reranker.py --model ../models/bge-reranker-v2-m3
"""
import argparse
import time

import torch
from sentence_transformers import CrossEncoder

from common import make_texts, peak_rss_mb, save_results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--n", type=int, default=128, help="number of (query, document) pairs")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = CrossEncoder(args.model, device="cpu")

    # One query against many documents: the real reranking shape.
    query = "how does a kv cache speed up decoding"
    pairs = [(query, doc) for doc in make_texts(args.n, seed=1)]

    model.predict(pairs[:8], batch_size=8)  # warm-up

    rows = []
    for bs in args.batch_sizes:
        t0 = time.perf_counter()
        model.predict(pairs, batch_size=bs)
        dt = time.perf_counter() - t0
        row = {"batch_size": bs, "pairs_per_s": round(args.n / dt, 2)}
        print(row)
        rows.append(row)

    save_results(f"st_reranker_t{args.threads}", {
        "engine": "sentence-transformers-crossencoder",
        "model": args.model,
        "threads": args.threads,
        "n_pairs": args.n,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "rows": rows,
    })


if __name__ == "__main__":
    main()
```

### Run it

```powershell
cd bench; python bench_st_encoder.py --model ../models/bge-m3; cd ..
```

```powershell
cd bench; python bench_st_reranker.py --model ../models/bge-reranker-v2-m3; cd ..
```

Look at three things:
1. **Throughput from batch 1 to 32.** At batch 1 the matrices are small and threads sit idle; bigger batches give the cores bigger GEMMs to split.
2. **`achieved_gflops` vs your CPU's peak** (the compute roof from Brick 0.2). That percentage is the encoder's equivalent of "% of bandwidth" for decode.
3. **Peak RSS.** Then see how much of it is just `import torch`: `python -c "import torch, psutil; print(psutil.Process().memory_info().rss/1e6)"`.

### Check yourself
- Why is an encoder batch compute-bound while decode is memory-bound, even though both multiply by the same kinds of weight matrices?
- Why doesn't bge-m3's 256M-parameter embedding table count towards FLOPs per token?
- At what sequence length does bge-m3's attention cost catch up with its linear layers?
- Why would weight-only INT8 quantisation barely speed up bge-m3, while it nearly doubles decode speed for Qwen3?

---

## Brick 0.5: llama.cpp baseline + results document

### Why this brick exists
llama.cpp is the reference CPU engine. Your final write-up compares against it.

### Theory

llama.cpp runs models in its own **GGUF** format, usually quantised (`Q8_0` = 8-bit, `Q4_0`/`Q4_K_M` = 4-bit). Its `llama-bench` tool reports two numbers:
- **`pp512`**: prompt processing (prefill) throughput for a 512-token prompt, in tokens/s. Compute-bound.
- **`tg128`**: text generation (decode) throughput over 128 tokens, in tokens/s. Memory-bound. Compare it with your roofline ceiling.

**Fair-comparison rules** (from the main plan, §8.1): same thread count, same quantisation level (`Q8_0` vs your future W8A16, `f16` vs bf16), same prompt and generation lengths.

### Steps (no code)

1. Download a prebuilt llama.cpp release for Windows (CPU / AVX2 build) from the `ggml-org/llama.cpp` GitHub releases page.
2. Get GGUF files of the same model:
   - **Q8_0:** the official `Qwen/Qwen3-0.6B-GGUF` repo.
   - **f16 and Q4_0:** make them yourself from your downloaded checkpoint, so you know exactly what's in them. Clone the llama.cpp source and install its Python requirements, convert to f16, then use the `llama-quantize` tool that ships with the release:

```powershell
python convert_hf_to_gguf.py models/qwen3-0.6b --outtype f16 --outfile models/qwen3-0.6b-f16.gguf
```

```powershell
.\llama-quantize.exe models\qwen3-0.6b-f16.gguf models\qwen3-0.6b-q4_0.gguf Q4_0
```

3. Run, with `-t` matching your thread count, once per file:

```powershell
.\llama-bench.exe -m models\qwen3-0.6b-q8_0.gguf -p 512 -n 128 -t 8
```

4. Compare `tg128` for f16, Q8_0 and Q4_0 with your roofline table. llama.cpp usually gets close to the ceiling. That gap between "close to the ceiling" and HF's number is what this whole project is about.

### Results document

Create `docs/BENCHMARKS_AND_ANALYSIS.md` and fill in the baseline sections now:

```markdown
# OmniServe: Benchmarks and Analysis

## 1. Hardware
- CPU: <model>, <cores>/<threads>, AVX2: yes/no, AVX-512: yes/no, VNNI: yes/no
- RAM: <size>, <type and speed>, <channels>
- Theoretical bandwidth: <x> GB/s · Measured (add): <y> GB/s (bench/membw.py)
- Theoretical fp32 compute: <z> GFLOP/s
- OS, Python, torch, transformers, sentence-transformers versions: <from requirements.lock>

## 2. Roofline (Qwen3-0.6B, 596M params, KV 224 KB/token fp32)
| Format | GB/token @ ctx 0 | Ceiling tok/s | GB/token @ ctx 4096 | Ceiling tok/s |
| fp32 | 2.38 | ... | 3.30 | ... |
| bf16 | 1.19 | ... | 2.11 | ... |
| int8 | 0.60 | ... | 1.51 | ... |
| int4 | 0.32 | ... | 1.23 | ... |

## 3. Decoder baselines
| Engine | Format | Threads | TTFT@512 (ms) | Decode tok/s @128 | Decode tok/s @4096 | Peak RSS (MB) |
| transformers | fp32 | 8 | | | | |
| llama.cpp | f16 | 8 | (pp512) | (tg128) | – | |
| llama.cpp | q8_0 | 8 | | | – | |
| llama.cpp | q4_0 | 8 | | | – | |

## 4. Embedding / reranking baselines
| Engine | Model | Batch | Texts or pairs/s | Tokens/s | Achieved GFLOP/s | Peak RSS (MB) |
| sentence-transformers | bge-m3 | 32 | | | | |
| sentence-transformers CrossEncoder | bge-reranker-v2-m3 | 32 | | – | – | |
```

(llama.cpp keeps its KV cache in f16 by default, half the size of our fp32 one. Mention that whenever you compare long-context numbers.)

### Check yourself
- llama.cpp `Q8_0` decodes about 2× faster than `f16`. Which line of your roofline table predicts that?
- Why is comparing your fp32 engine against llama.cpp `Q4_0` unfair?
- Why does int4 help much less at 4K context than at short context?

---

## Phase 0 done when
- [ ] Environment installed, `requirements.lock` saved, all three models downloaded.
- [ ] Bandwidth measured; roofline table filled for your machine.
- [ ] HF, sentence-transformers (embeddings + reranker) and llama.cpp baselines recorded in `docs/BENCHMARKS_AND_ANALYSIS.md`.
- [ ] You can answer every "Check yourself" question without notes.
