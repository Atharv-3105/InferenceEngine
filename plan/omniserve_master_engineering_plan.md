# OmniServe: Engineering Plan (v2)

> v1 of this plan is kept in `omniserve_master_engineering_plan.v1.md` for reference.

## 0. Working Rules (read first)

1. **I write the core by hand.** Model forward passes, layers, block manager, prefix cache, scheduler, and the C++ kernel are written by me. AI assistants are used only for: FastAPI glue, benchmark/plot scaffolding, test boilerplate, and as a *reviewer* of code I wrote. If I can't explain a line in an interview, it doesn't ship.
2. **Concrete before abstract.** Build one model end-to-end first. Extract abstractions only when a second real model shows what actually differs.
3. **Every claim has a number.** No feature is "done" until it has a test (correctness) or a benchmark (performance) attached.
4. **Honest scope.** Supported = listed in the model matrix below and passing the parity matrix in CI. Everything else is explicitly out of scope.
5. **Pin versions at project start.** Use whatever is current stable for each dependency on day 1 and pin them in `pyproject.toml`. Don't copy version numbers from this document.

---

## 1. Goal

**OmniServe** is a local-first, CPU-only, OpenAI-compatible inference engine that serves **decoder LLMs** (chat/completions) and **encoder models** (embeddings, reranking) side by side on one machine, where:

- **Models are swappable by configuration.** Pointing the engine at a Hugging Face model directory of a supported architecture family is enough: architecture, weight names, chat template, stop tokens, pooling, and query prompts are all read from the model's own files.
- **Both workloads share the CPU fairly.** A unified scheduler keeps chat streaming latency (TPOT) stable while bulk embedding jobs run.
- **Performance is measured and explained**, against real baselines (HF `transformers`, `sentence-transformers`, `llama.cpp`), with a roofline analysis of where the time goes.

**Dogfooding target:** ArXivMind / KnowYourRepo run their embedding, reranking, and generation fully on OmniServe.

### Non-goals (v1)
- GPU/CUDA support (a Triton port is a stretch goal, see §9).
- Arbitrary architectures: Gemma, Mistral sliding window, MoE, ModernBERT, NomicBERT, multimodal.
- bge-m3's sparse (lexical-weight) and ColBERT (multi-vector) outputs. Dense embeddings only.
- Speculative decoding, constrained (JSON/regex) decoding: stretch goals.
- Beating `llama.cpp`. The goal is to understand and explain the gap, not to win.

---

## 2. Supported Model Matrix (v1), final

| Role | `architectures` | Model | Family details read from config |
| :--- | :--- | :--- | :--- |
| **Chat (primary)** | `Qwen3ForCausalLM` | `Qwen/Qwen3-0.6B` | QK-norm, explicit `head_dim` (16 heads × 128 = 2048 ≠ hidden 1024), no QKV bias, GQA (8 KV heads), tied embeddings, thinking-mode chat template |
| Chat (Phase 2 breadth) | `Qwen2ForCausalLM` | `Qwen/Qwen2.5-0.5B-Instruct` | QKV bias, no QK-norm, derived `head_dim` |
| Chat (Phase 2 breadth) | `LlamaForCausalLM` | `HuggingFaceTB/SmolLM2-360M-Instruct` (+ `meta-llama/Llama-3.2-1B-Instruct`, gated licence) | no bias, `rope_scaling` (Llama 3), tied/untied embeddings |
| **Embeddings (primary)** | `XLMRobertaModel` | `BAAI/bge-m3` (dense only) | Bidirectional encoder, post-norm, learned absolute positions with RoBERTa's `padding_idx` offset, CLS pooling + L2 normalise, 8K context |
| **Reranker (primary)** | `XLMRobertaForSequenceClassification` | `BAAI/bge-reranker-v2-m3` | Same backbone + classification head on the CLS token, one relevance logit |
| Embeddings (second family) | Qwen3 decoder body | `Qwen/Qwen3-Embedding-0.6B` | Causal decoder used for embedding: last-token pooling, EOS appended by the tokenizer, query instruction prompts, Matryoshka dims |

- The three chat families share **one parameterised Llama-style implementation**.
- The primary embedder and reranker are **one encoder architecture (XLM-RoBERTa) with two heads**.
- **Qwen3-Embedding proves the embedding path doesn't care what kind of backbone it gets**: a decoder model runs through the same prefill code as chat, writes no KV cache, and is pooled at its last token. It also proves that **architecture ≠ task**: its checkpoint describes a Qwen3 decoder, so the task (generate / embed / score) comes from the sentence-transformers files (`modules.json`, `1_Pooling/config.json`) or the engine config, never from `architectures` alone.

**Definition of "adding a model":** add a registry entry (if new family: a weight-name map + config flags) → the parity matrix test passes. Nothing else changes.

---

## 3. Architecture Decision Records

| ADR | Decision | Rejected | Rationale |
| :--- | :--- | :--- | :--- |
| **01** Language | Python control plane + PyTorch CPU tensors; **one** C++17 kernel via `torch.utils.cpp_extension` | Pure C++; pure NumPy | Iteration speed in Python; C++ only where a profile proves it's needed. |
| **02** Model support | **Registry keyed on (`architectures`, task)**, mapping to a family class + weight-name map + config flags. Task = generate / embed / score, read from sentence-transformers files or engine config | One class per model; inferring the task from `architectures` | Same approach as vLLM/llama.cpp. The same architecture string can serve different tasks (Qwen3 chat vs Qwen3-Embedding). |
| **03** Runners | Decoder path (stateful, KV cache) and bidirectional-encoder path (stateless, single pass). Decoder-backbone embedders use the decoder's prefill path with KV writes disabled | One unified forward loop; a third path for decoder embedders | Decoders are stateful across many steps; XLM-R is single-pass with bidirectional attention. A decoder embedder is "prefill without cache + pooling", so it needs no new path. |
| **04** KV memory | Pre-allocated block pool (`block_size=16`) + per-sequence block tables | `torch.cat` growth | `torch.cat` re-copies the whole cache every step. Qwen3-0.6B's KV is large for its size (28 layers × 8 KV heads × 128 dims ≈ 224 KB/token fp32, ~900 MB at 4K tokens), so a few long concurrent chats really can exhaust a RAM budget. Paging gives copy-free allocation, prefix sharing, and real preemption. At long context, KV reads are also a large share of decode memory traffic, which feeds the Phase 6 kernel choice. |
| **05** Prefix reuse | **Hash-based prefix caching** over full 16-token blocks (hash = f(parent_hash, block tokens)), ref-counted, LRU eviction | Radix tree (SGLang) | Simpler, block-aligned, fits the block pool directly. A real radix tree is a stretch goal; naming is kept accurate. |
| **06** Scheduling | **Unified scheduler** with a per-tick compute budget across decode steps, prefill chunks, and embedding/rerank micro-batches; decode has priority | Two independent engines/servers | All workloads compete for the same cores and memory bandwidth. A 568M-parameter encoder ingesting a corpus will crush chat TPOT without coordination. This is the reason the engine is unified. |
| **07** Quantisation | **Decode:** weight-only W8A16 / W4A16 (per-channel INT8; group-wise INT4, `group_size=128`). **Encoders/rerankers/prefill:** dynamic W8A8 (int8 weights *and* activations) via PyTorch's oneDNN int8 linear | One scheme for everything; a hand-written W8A8 GEMM | Batch-1 decode is a memory-bound GEMV, so fewer weight bytes is the win. Encoder batches and prefill are compute-bound GEMMs: weight-only quantisation saves RAM but barely saves time, so speed needs int8 *arithmetic*. We use oneDNN for that rather than writing a GEMM that won't beat it. |
| **08** Concurrency | FastAPI on the asyncio loop → `queue.Queue` → dedicated engine thread; results returned via `loop.call_soon_threadsafe` | Forward pass inside the event loop | Forward passes are CPU-bound and would block SSE streaming and health checks. |

---

## 4. High-Level Architecture

```text
 FastAPI (asyncio)   /v1/chat/completions (SSE) · /v1/embeddings · /v1/rerank · /metrics
        │  queue.Queue                                       ▲ call_soon_threadsafe
        ▼                                                    │
 ┌──────────────────────── Engine thread ──────────────────────────────┐
 │  Unified Scheduler  (per-tick budget; decode > prefill > embed/rank) │
 │     ├─ Decoder queue: WAITING / RUNNING / PREEMPTED                  │
 │     └─ Embed/rerank queue: length-sorted token-budget micro-batches  │
 │                                                                      │
 │  Decoder path (Llama family)          Encoder path (XLM-R family)    │
 │   BlockManager + PrefixCache           packed, length-sorted batches │
 │   forward with paged KV                bidirectional forward         │
 │   sampling, stop tokens                CLS pool → normalise (bge-m3) │
 │   prefill-only, no KV → last-token     CLS → classifier (reranker)   │
 │     pool (Qwen3-Embedding)                                           │
 │                                                                      │
 │  Model Registry → Loader (safetensors, quantise) → Tokenizer+template│
 └──────────────────────────────────────────────────────────────────────┘
```

---

## 5. Repository Layout

Files appear only when the phase that needs them starts. No abstract base classes up front.

```text
inferenceEngine/
├── pyproject.toml
├── omniserve/
│   ├── config.py          # EngineConfig + parsing of config.json / generation_config.json
│   ├── registry.py        # (architectures, task) -> (family class, weight-name map, flags)
│   ├── loader.py          # safetensors loading, name mapping, quantisation
│   ├── tokenizer.py       # `tokenizers` + Jinja chat_template
│   ├── layers.py          # RMSNorm, LayerNorm, RoPE, SwiGLU, GELU
│   ├── models/
│   │   ├── llama_family.py  # Qwen3 / Qwen2 / Llama via config flags (+ embedding mode)
│   │   └── xlmr_family.py   # XLM-RoBERTa: embedding head + classification head
│   ├── pooling.py         # CLS / last-token pooling, normalise, Matryoshka, int8/binary output
│   ├── kv/
│   │   ├── block_manager.py # block pool, block tables, ref counts
│   │   └── prefix_cache.py  # hash-based prefix caching, LRU eviction
│   ├── scheduler.py       # decoder + embed/rerank queues, unified tick policy, preemption
│   ├── engine.py          # engine thread, step loop
│   └── server.py          # OpenAI-compatible API, SSE, Prometheus metrics
├── csrc/                  # Phase 6 only: the one C++ kernel
├── tests/
├── bench/
└── docs/
    └── BENCHMARKS_AND_ANALYSIS.md
```

### Dependencies
- **Runtime:** `torch` (CPU wheel), `safetensors`, `tokenizers`, `jinja2`, `numpy`; Phase 5 adds `fastapi`, `uvicorn`, `prometheus-client`, `psutil`.
- **Test/bench only (never imported by `omniserve/`):** `transformers` (≥ 4.51 for Qwen3), `sentence-transformers`, `pytest`, `httpx`, `matplotlib`, `py-spy`.
- **Rule:** no `transformers` modelling code (`AutoModel`, `pipeline`, `.generate`) anywhere in `omniserve/`. It is used only as the reference in tests and baselines.

---

## 6. Component Specifications

### 6.1 Registry, config, loader
- `registry.py` maps `(architectures, task)` to `(family_class, weight_name_map, flags)`. Flags come from `config.json` (e.g. `attention_bias`, QK-norm presence, `tie_word_embeddings`, `rope_scaling`, `head_dim`).
- Task detection: a `modules.json` with a Pooling module → embed; `XLMRobertaForSequenceClassification` → score; otherwise generate. The engine config can always override it.
- Weight-name maps translate checkpoint names (`model.layers.{i}.self_attn.q_proj.weight`, `encoder.layer.{i}.attention.self.query.weight`, …) to internal names, including checkpoints saved without the `model.` prefix. Loading fails loudly on missing or unexpected tensors.
- Unsupported architecture → clear error listing the supported ones.
- `loader.py` loads via `safetensors.safe_open(..., framework="pt")`. If a repo only ships `pytorch_model.bin`, convert it once to safetensors with a small script (`torch.load(..., weights_only=True)`); the engine itself only reads safetensors.

### 6.2 Tokenizer and prompt formatting
- `tokenizers.Tokenizer.from_file("tokenizer.json")`.
- Chat prompts rendered with the model's own `chat_template` (Jinja), including template variables such as Qwen3's `enable_thinking`. No hardcoded prompt formats.
- Stop tokens / EOS / default sampling params from `generation_config.json`.
- Special-token handling is per task: chat encodes with `add_special_tokens=False` (the template writes them); embedders and rerankers encode with `add_special_tokens=True` (XLM-R needs `<s> … </s>`; Qwen3-Embedding needs `<|endoftext|>` appended for last-token pooling).
- Query instruction prompts for embedders come from `config_sentence_transformers.json`.

### 6.3 Llama-family decoder
- One parameterised implementation: RMSNorm, RoPE with `rope_theta` and Llama-3 `rope_scaling`, GQA, SwiGLU MLP, optional QKV bias (Qwen2), optional QK-norm (Qwen3), tied/untied LM head.
- Attention over the paged KV cache via block tables. In Python this is a block gather followed by SDPA; that copy cost is **known and measured** in the profile, and is a candidate for the Phase 6 kernel.
- Embedding mode: packed prefill with a per-sequence causal mask, no KV writes, no LM head; returns the hidden state at each sequence's last token.
- Sampling: greedy, temperature, top-p, top-k; per-request seeds.

### 6.4 KV block manager and prefix cache
- At startup, allocate `k_cache` / `v_cache` as `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]` from a configured `kv_cache_mb`.
- Block tables map logical positions → physical block ids; free list; ref counts.
- Prefix cache: hash each **full** block as `hash((parent_hash, tuple(block_tokens)))`; on admission, reuse matching blocks (`ref_count += 1`) and skip their prefill. Partial last blocks are never shared, so no copy-on-write is needed in v1. Evict unreferenced cached blocks LRU when the free list is empty.

### 6.5 Decoder scheduling
- Each tick: (1) continue RUNNING sequences with one decode token each; (2) admit WAITING sequences if blocks are available, with **chunked prefill** (max prefill tokens per tick) so long prompts don't stall decodes; (3) if blocks run out, preempt the most recently admitted sequence (free its blocks, recompute later).

### 6.6 Embedding and reranking
- Collect requests within a short window (e.g. 5 ms or N requests), sort by length, pack greedily under a token budget. bge-m3 accepts up to 8,192 tokens, and attention cost grows with the square of length, so the budget counts `Σ len²` for attention as well as `Σ len` for the linear layers.
- XLM-R position ids start at `padding_idx + 1 = 2`, not 0: a RoBERTa quirk that silently breaks parity if missed.
- Pooling and normalisation come from the model's sentence-transformers config: CLS for bge-m3, last-token for Qwen3-Embedding.
- Matryoshka truncation `emb[:, :dim]` + re-normalise **only for models trained for it** (Qwen3-Embedding). Truncating bge-m3 is refused, because it wasn't trained to keep quality when truncated.
- Output encodings: `fp32` / `int8` / `binary` (`np.packbits(emb > 0)`).
- Reranker: `(query, document)` pairs encoded together as one sequence; the classifier on the CLS token returns one logit; optional sigmoid to [0, 1].

### 6.7 Unified scheduler
- Per tick, a compute budget (in tokens) is spent in priority order: decode tokens for all RUNNING sequences → prefill chunks → embedding/rerank micro-batches with whatever budget is left.
- Guarantee: embedding/rerank work can never take a whole tick while decode sequences are running (configurable reserve).
- This policy is what the contention benchmark (§8.3) validates.

### 6.8 Server
- `/v1/chat/completions` (streaming SSE via FastAPI `StreamingResponse`, and non-streaming), `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/models`, `/health`, `/metrics`.
- Metrics: queue depths, running sequences, free blocks, prefix-cache hit rate, TTFT/TPOT histograms, embedding batch sizes and tokens/s, RSS.

---

## 7. Phased Roadmap and Verification Gates

Estimated at ~10–12 hours/week alongside a full-time job. A phase isn't done until its gate passes.

### Phase 0: Baselines and harness (≈1 week)
- **Build:** benchmark harness; run HF `transformers` (Qwen3-0.6B), `sentence-transformers` (bge-m3 embeddings, bge-reranker-v2-m3 scoring), and `llama.cpp` (Qwen3-0.6B GGUF). Record hardware: CPU model, cores/threads, measured memory bandwidth for the roofline.
- **Gate:** baseline numbers saved in `docs/BENCHMARKS_AND_ANALYSIS.md` (decode tokens/s, TTFT, embedding and rerank throughput, peak RSS). These are the numbers every later phase is compared to.

### Phase 1: One decoder, end to end (≈2 weeks)
- **Build:** `config.py`, `loader.py`, `tokenizer.py` (with chat template), `layers.py`, Qwen3-0.6B forward pass (including QK-norm) with a simple contiguous KV cache, greedy + sampling.
- **Gate:**
  - FP32, single sequence, greedy: **token-for-token identical** to HF over 128 generated tokens on a fixed prompt set.
  - All-position logits within `atol=1e-3` of HF (starting tolerance; adjust with justification if matmul ordering differs).

### Phase 2: Model-agnostic decoder (≈1.5 weeks)
- **Build:** add Qwen2.5 (QKV bias, no QK-norm) and SmolLM2 (Llama). Only now extract `registry.py`, weight-name maps, and config flags, based on the actual differences between the three.
- **Gate:** `test_parity_matrix.py` passes for all three decoders in CI. Adding Llama-3.2-1B requires only a registry entry (no new code) and passes too.

### Phase 3: Paged KV, continuous batching, prefix caching (≈2.5 weeks)
- **Build:** `block_manager.py`, `prefix_cache.py`, decoder side of `scheduler.py`, `engine.py` step loop.
- **Gate:**
  - Stress test: 16 concurrent mixed-length requests with a deliberately tiny block pool → preemption happens, every request completes, and `free_blocks == total_blocks` afterwards (no leaks).
  - **Batch invariance:** a prompt produces the same greedy output alone and inside a batch of 8. If exact equality is impossible because of reduction order, document why and switch to a logit tolerance; that analysis goes in the write-up.
  - Prefix cache: report the TTFT reduction on repeated 1,000-token prefixes (reported, not gated; it's expected by construction).

### Phase 4: Embeddings and reranking (≈2.5 weeks)
- **Build:** `xlmr_family.py` (bge-m3 + bge-reranker-v2-m3), `pooling.py`, length-sorted token-budget batching; Qwen3-Embedding-0.6B as the second family through the decoder's prefill path; dynamic W8A8 for encoder batches.
- **Gate:**
  - FP32 cosine similarity ≥ 0.999 vs `sentence-transformers` for bge-m3 and Qwen3-Embedding (queries with instruction prompts and documents).
  - Reranker logits within `atol=1e-3` of `sentence-transformers`' `CrossEncoder`, and identical ranking on a fixed query/document set.
  - Quantised encoders (W8A8): **report** throughput gain and retrieval quality (Recall@10 on one small MTEB retrieval subset). Set a quality gate only after seeing real numbers.
  - Peak RSS: **measured and compared** against `sentence-transformers` on the same inputs.

### Phase 5: Unified scheduler and server (≈2 weeks)
- **Build:** embed/rerank queue + unified tick policy in `scheduler.py`; `server.py` with all endpoints and metrics.
- **Gate:**
  - The OpenAI Python client works unchanged against the server for chat (streaming), embeddings, and models list; `/v1/rerank` follows the common Jina/Cohere request shape.
  - **Contention benchmark** (§8.3): chat TPOT p99 during a bulk embedding job is reported with the unified policy on vs off. The policy must measurably reduce TPOT p99 degradation.

### Phase 6: One C++ kernel (≈2 weeks)
- **Decide by profile, not upfront.** Profile decode with `py-spy` (works on Windows) and Intel VTune or `perf` under WSL2. Pick **one**:
  - **W8A16/W4A16 dequant-GEMV** for batch-1 decode (likely at short context: linear layers dominate), or
  - **Paged-attention decode kernel** reading KV blocks in place (likely at long context: Qwen3's 224 KB/token KV makes the gather and attention a big share).
- **Gate:** kernel output matches the Python reference within tolerance; speedup reported and explained on the roofline (achieved bytes/s vs measured memory bandwidth).

### Phase 7: Benchmarks, write-up, dogfooding (≈1.5 weeks)
- **Build:** final benchmark runs, `docs/BENCHMARKS_AND_ANALYSIS.md`, README; point ArXivMind (or KnowYourRepo) at OmniServe for embeddings, reranking, and generation.
- **Gate:** the write-up is complete (§8.4) and the dogfooded app runs end to end on OmniServe.

---

## 8. Benchmarks and Write-Up

### 8.1 Fairness rules
- Same machine, same thread count (`torch.set_num_threads` = `llama.cpp -t`), same prompts, same input/output lengths, warm-up runs excluded.
- Same quantisation level when comparing to `llama.cpp` (Q8_0 vs W8A16, Q4_0 vs W4A16), plus FP32/BF16 rows. Note KV-cache dtype differences (llama.cpp defaults to f16 KV).
- Report median and p99, not best runs.

### 8.2 Decoder and encoder benchmarks
- Decoder: Poisson arrivals at several request rates → TTFT, TPOT, throughput, goodput (requests meeting a TTFT/TPOT SLO). Batch-1 tokens/s per quantisation level and context length.
- Embeddings/rerank: tokens/s and sequences/s vs batch token budget, padding fraction saved by length sorting, achieved GFLOP/s vs peak (they're compute-bound), peak RSS, quantised recall.

### 8.3 Contention benchmark
- One client streams chat continuously; another submits a bulk job of ~1,000 chunks (~300 tokens each) to `/v1/embeddings`. A 568M encoder needs roughly 1 second per 512-token chunk on a laptop CPU, so this is already ~10+ minutes of compute.
- Plot TPOT over time and p99 with: (a) no embedding load, (b) embedding load with naive FIFO, (c) embedding load with the unified policy.

### 8.4 `BENCHMARKS_AND_ANALYSIS.md` outline
1. Hardware and measured memory bandwidth.
2. Roofline: bytes per decoded token (weights + KV at context) vs bandwidth → theoretical max tokens/s per quantisation level; FLOPs per embedded token vs peak compute.
3. Profiles (flame graphs) before/after the C++ kernel.
4. Decoder, embedding/rerank, and contention results.
5. Batch-invariance findings.
6. Why `llama.cpp` is faster, with specifics.
7. What didn't work.

---

## 9. Stretch Goals (after v1 is shipped and written up)
- **Triton port** of the Phase 6 kernel (or a paged-attention decode kernel) on a Kaggle/Colab T4, compared to the CPU version.
- The Phase 6 kernel option not chosen.
- **Qwen3-Reranker-0.6B**: reranking as a causal LM scoring "yes" vs "no" logits, reusing the full decoder.
- **Speculative decoding** with a same-vocabulary pair (e.g. Qwen3-0.6B drafting for Qwen3-1.7B), rejection sampling, and an honest measured speedup on CPU.
- **Constrained decoding** (JSON schema / regex → token masks).
- bge-m3 sparse and ColBERT outputs.
- A real **radix tree** prefix cache, compared with the hash-based one.

---

## 10. Risks

| Risk | Mitigation |
| :--- | :--- |
| Scope creep | Stretch goals are locked until Phase 7 is done. |
| RAM: three ~0.6B models in fp32 ≈ 7 GB, plus KV cache | Serve encoders in bf16 or int8 once parity is proven in fp32; size the KV pool from a configured budget. |
| Encoders are compute-bound and slow on CPU | Smaller bulk benchmarks; W8A8 via oneDNN; report achieved GFLOP/s honestly. |
| A repo ships only `pytorch_model.bin` | One-time conversion script to safetensors (`weights_only=True` load). |
| Python overhead dominates the step loop at small batch | Measure it in the profile; it's a legitimate write-up finding, not a failure. |
| Exact parity breaks under batching | Documented tolerance + batch-invariance analysis (Phase 3). |
| Windows tooling gaps (`perf`, compiler setup for C++ extensions) | `py-spy` + VTune on Windows, or do Phase 6 under WSL2. |
| Llama-3.2 gated licence | Optional; SmolLM2 already covers the Llama family. |
