# OmniServe: Master Architecture & Implementation Plan

> **Instructions for AI Coding Assistant:**
> You are acting as a Staff Inference Systems Engineer helping build **`OmniServe`**—a CPU-first, low-memory, production-grade Inference Engine written from scratch.
> **CRITICAL CONSTRAINTS:**
> 1. **NO runtime `transformers` modeling code** (`AutoModel`, `pipeline()`, `.generate()` are strictly BANNED). Only load raw `.safetensors` weights and `config.json` / `tokenizer.json`.
> 2. **NO GPU / CUDA dependencies** (`torch` CPU wheel only). Optimize strictly for CPU memory bandwidth, L2/L3 cache locality, and low Peak RSS RAM.
> 3. **NO gRPC between Python and C++**—use `pybind11` / `torch.utils.cpp_extension` with zero-copy `torch::Tensor` pointers (`py::gil_scoped_release`).
> 4. Follow the phased build order strictly. Do not skip ahead until each phase passes its **Verification Gate**.

---

## 1. Project Overview & Goals
**OmniServe** is a unified, local-first, OpenAI-compatible inference server (`http://localhost:8000`) capable of running both:
1. **Bidirectional Encoder Models (Embeddings & Cross-Encoder Rerankers)** via a stateless, length-sorted, unpadded pooling pipeline (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`).
2. **Autoregressive Decoder-Only LLMs** via a stateful Paged KV-Cache, Continuous Batching, and Radix Prefix Caching pipeline (`HuggingFaceTB/SmolLM2-135M`, `Qwen/Qwen2.5-0.5B-Instruct`).

---

## 2. Architecture Decision Records (ADRs)

| ADR # | Decision Area | Chosen Approach | Rejected Alternative | Architectural Rationale (CPU & Local-First Context) |
| :--- | :--- | :--- | :--- | :--- |
| **ADR-01** | **Core Language & Compute Backend** | **Python 3.11+ Control Plane + PyTorch CPU (`torch.compile` / `oneDNN`) + C++17 (`pybind11`)** for hot kernels | Pure C++ from scratch OR Pure Python/NumPy | Pure C++ slows iteration by 3x on tokenizer/HTTP boilerplate; pure Python is too slow for inner loops. Hybrid lets us build the scheduler/control plane rapidly in Python while compiling fused INT8 linear & RoPE/attention ops via C++/`oneDNN`. |
| **ADR-02** | **Execution Isolation** | **Shared Weight/Memory Pool + Specialized Execution Runners** (`DecoderRunner` vs. `PoolingRunner`) | Single unified execution loop for both model types | Decoders are stateful across 100+ iterations (KV-cache, preemption); encoders are stateless 1-pass pipelines. Isolating runners eliminates branching overhead while sharing weights and RAM budgets. |
| **ADR-03** | **Memory Management** | **Pre-allocated Physical KV Block Pool** + `mmap` zero-copy weight loading | Dynamic `torch.cat` KV-cache growth | Dynamic `torch.cat` copies the entire KV tensor on every decode step ($O(N^2)$ memory traffic). Pre-allocating fixed-size blocks (`block_size = 16`) eliminates fragmentation and allocation jitter. |
| **ADR-04** | **Batching Strategy** | **Dual-Mode Scheduling:** Iteration-level Continuous Batching (Decoders) + Length-Sorted Token-Budget Batching (Encoders) | Uniform static batching | Static batching wastes >70% compute on padding (encoders) and idle slots waiting for long outputs (decoders). Each runner gets its optimal batching primitive. |
| **ADR-05** | **Quantization Strategy** | **W8A8 / W4A16 Weight Quantization** + **Matryoshka (MRL) & Binary/INT8 Vector Output** | FP32 / FP16 weights everywhere | CPU inference is overwhelmingly memory-bandwidth bound. Dropping weights from FP32 (4 bytes) to INT8/INT4 cuts RAM footprint by 4x–8x and doubles L2/L3 cache hit rates. |
| **ADR-06** | **IPC & API Layer** | **FastAPI (Async Ingress) $\rightarrow$ Lock-Free Queue $\rightarrow$ Dedicated Engine Background Thread** | Running model forward pass inside FastAPI async event loop | PyTorch/C++ forward passes are CPU-bound and block the GIL/event loop. Isolating the `EngineLoop` in a dedicated worker thread keeps SSE streaming and health checks responsive. |

---

## 3. Tech Stack
* **Languages:** Python 3.11+ (Control plane, schedulers, API) + C++17 (`pybind11` + OpenMP for hot kernels).
* **Tensor Runtime:** PyTorch 2.15+ (CPU-only wheel leveraging `oneDNN` and `torch.nn.functional.scaled_dot_product_attention`).
* **Weights & Tokenization:** `safetensors` (`mmap` zero-copy loading), `tokenizers` (Rust-backed fast tokenization).
* **Caching & Constrained Decoding:** `xxhash` (block hashing for Radix Prefix Cache), `interegular` + `pydantic` (FSM/DFA regex & JSON schema logit masking).
* **API & Telemetry:** `FastAPI` (0.165+), `uvicorn`, `sse-starlette`, `prometheus-client`, `rich`, `psutil`.
* **Testing & Benchmarking:** `pytest`, `httpx`, `numpy`.

---

## 4. High-Level Architecture (HLD)

```text
===================================================================================
                         LAYER 1: INGRESS & API GATEWAY
  [OpenAI-Compatible REST/SSE]  (/v1/chat/completions, /v1/embeddings, /v1/rerank)
         │                                                          ▲
         ▼ (asyncio.Queue Ingress)                                  │ (Future / SSE Stream)
===================================================================================
                      LAYER 2: UNIFIED CONTROL & MEMORY PLANE
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                        Global RAM Budget Coordinator                        │
  │      (Enforces hard RSS RAM cap; partitions KV-Block Pool vs Activations)   │
  └──────────────────────────────────┬──────────────────────────────────────────┘
                                     │
         ┌───────────────────────────┴───────────────────────────┐
         ▼                                                       ▼
  ┌─────────────────────────────┐                 ┌─────────────────────────────┐
  │  Decoder Scheduler          │                 │  Pooling / Encoder Batcher  │
  │  • Waiting / Running Queues │                 │  • Length-Sorted Buckets    │
  │  • Preemption / Recomputation│                 │  • Max-Token Ceiling        │
  │  • Radix Prefix Cache Tree  │                 │  • Micro-Batch Window (5ms) │
  └──────────────┬──────────────┘                 └──────────────┬──────────────┘
                 │                                               │
===================================================================================
                       LAYER 3: SPECIALIZED EXECUTION PLANE
                 ▼                                               ▼
  ┌─────────────────────────────┐                 ┌─────────────────────────────┐
  │  Autoregressive Runner      │                 │  Pooling / Encoder Runner   │
  │  • Prefill + Decode Mixing  │                 │  • Unpadded Tensor Packing  │
  │  • Paged Attention Gather   │                 │  • Bidirectional Attention  │
  │  • FSM Logit Masking (JSON) │                 │  • Mean/CLS Pool + L2 Norm  │
  │  • Speculative Verification │                 │  • MRL Slice + INT8/Bin Vec │
  └──────────────┬──────────────┘                 └──────────────┬──────────────┘
                 │                                               │
                 └───────────────────────┬───────────────────────┘
                                         ▼
  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                   Shared Model Registry & Tensor Runtime                    │
  │   • mmap Safetensors Loader   • C++ W8A8/W4A16 Linear Kernels   • Tokenizer │
  └─────────────────────────────────────────────────────────────────────────────┘
```

### Architectural Invariants
1. **Execution Isolation:** Decoder models and Encoder models share weights/tokenizers and a global RAM monitor, but run through **separate execution runners**. Never route stateless embedding requests through the Paged KV-Cache.
2. **Thread Separation:** `FastAPI` runs on the main `asyncio` event loop; `OmniEngine.step()` runs in a dedicated background worker thread communicating via thread-safe queues and `loop.call_soon_threadsafe()` to resolve client `asyncio.Future`s.

---

## 5. Repository Directory Structure (LLD)

```text
omniserve/
├── pyproject.toml
├── csrc/
│   ├── setup.py
│   ├── quantized_linear.cpp      # OpenMP + AVX2/NEON W8A8 & W4A16 fused linear op
│   └── paged_kv_gather.cpp       # Fast non-contiguous KV block scatter/gather
├── omniserve/
│   ├── __init__.py
│   ├── core/
│   │   ├── config.py             # EngineConfig, ModelConfig, MemoryBudgetConfig
│   │   ├── tokenizer.py          # Thread-safe wrapper around HuggingFace `tokenizers`
│   │   ├── weight_loader.py      # Zero-copy safetensors mmap + INT8/INT4 weight packer
│   │   └── layers.py             # RMSNorm, LayerNorm, RoPE, SwiGLU, GELU, GQA, QuantLinear
│   ├── memory/
│   │   ├── block_manager.py      # PhysicalBlockPool, BlockTable, CoW allocator
│   │   └── radix_cache.py        # Prefix tree mapping xxhash64 block hashes -> block_ids
│   ├── scheduler/
│   │   ├── sequence.py           # Sequence, SequenceStatus (WAITING, RUNNING, PREEMPTED, FINISHED)
│   │   ├── decoder_scheduler.py  # Iteration-level continuous batching + preemption
│   │   └── pooling_batcher.py    # Length-sorted 2D token-budget micro-batcher
│   ├── runners/
│   │   ├── base_runner.py        # Abstract Runner interface
│   │   ├── decoder_runner.py     # Llama/Qwen forward pass + PagedAttention + FSM + Speculative
│   │   └── pooling_runner.py     # BERT/BGE/CrossEncoder forward + Pooling + MRL + Quantization
│   ├── constrained/
│   │   └── fsm_masker.py         # Regex/JSON Schema -> DFA state -> valid token bitmask
│   ├── engine.py                 # OmniEngine unified tick loop & RAM budget coordinator
│   └── server.py                 # FastAPI OpenAI-compatible REST/SSE + Prometheus metrics
├── benchmarks/
│   ├── bench_embeddings.py       # Throughput, Peak RSS RAM & Recall vs SentenceTransformers
│   └── bench_llm.py              # Poisson arrival load generator: TTFT, TPOT, Goodput curves
└── tests/
    ├── test_pooling_parity.py    # Numerical cosine similarity check vs reference BERT/BGE
    ├── test_decoder_parity.py    # Greedy token-by-token parity vs reference Llama/Qwen
    ├── test_block_manager.py     # Unit tests for block allocation, CoW, preemption, Radix hits
    └── test_fsm_masker.py        # Validates 100% schema-compliant JSON generation
```

---

## 6. Low-Level Component Specifications

### 6.1 `omniserve/core/weight_loader.py` & `layers.py`
* Load `.safetensors` using `safetensors.safe_open(..., framework="pt", device="cpu")` (`mmap` backed).
* Implement `QuantLinear`: supports `fp32`/`bf16` fallback plus `W8A8` (per-channel INT8 weight quantization with dynamic per-token INT8 activation scaling) and `W4A16` (group-wise `group_size=128` 4-bit packed weights).
* Implement transformer primitives from scratch: `RMSNorm`, `LayerNorm`, `RotaryEmbedding` (precomputed `cos`/`sin` cache), `SwiGLU`, `GELU`, and `GroupedQueryAttention` (GQA).

### 6.2 `omniserve/scheduler/pooling_batcher.py` & `runners/pooling_runner.py`
* **Length-Sorted Token-Budget Batching:**
  * Collect pending `PoolingRequest`s within a short coalescing window (e.g., `5ms` or until queue reaches threshold).
  * Sort requests ascending by `len(token_ids)`.
  * Greedily pack requests into a micro-batch while `batch_size * max_seq_len_in_batch <= max_batch_tokens` (e.g., `4096`), eliminating >85% of `<PAD>` token compute.
* **Pooling & Output Compression:**
  * Support `mean` pooling (attention-mask weighted) and `cls` pooling (for Cross-Encoder rerankers).
  * Support **Matryoshka Representation Learning (MRL)** truncation (`emb[:, :truncate_dim]`) followed by L2 normalization.
  * Support output vector quantization: `fp32`, `int8`, and `binary` (`np.packbits((emb > 0).astype(np.uint8), axis=-1)`).

### 6.3 `omniserve/memory/block_manager.py` & `radix_cache.py`
* Pre-allocate two physical tensors at startup based on `kv_cache_memory_mb`:
  * `k_cache`: `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`
  * `v_cache`: `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`
  * Default `block_size = 16`.
* **`BlockTable`:** Maps logical token positions of a `Sequence` to physical `block_id`s.
* **`RadixPrefixCache`:** Computes cumulative `xxhash64` hashes for every full 16-token block. On incoming prompts, walks the prefix tree to reuse existing physical blocks (`ref_count += 1`), skipping prefill computation for shared system prompts/RAG contexts. Implement Copy-on-Write (CoW) when a shared block is partially appended.

### 6.4 `omniserve/scheduler/decoder_scheduler.py` & `runners/decoder_runner.py`
* **Continuous Batching Loop:** Every engine step:
  1. Admits `WAITING` sequences if `BlockManager` has enough free blocks for their prompt.
  2. Runs mixed/batched forward pass (Prefill for new sequences; 1-token Decode for running sequences).
  3. If physical KV blocks run out mid-generation, preempts the lowest-priority/latest-arrived sequence (`RUNNING -> PREEMPTED`), frees its blocks, and recomputes its KV-cache when memory frees up.
* **Speculative Decoding (Optional Mode):** Pairs a tiny draft model (e.g., `SmolLM2-135M`) generating $K=4$ draft tokens with target model verification in a single parallel forward pass using rejection sampling.

### 6.5 `omniserve/constrained/fsm_masker.py`
* Compiles regex or Pydantic JSON schemas into a deterministic finite automaton (`interegular`).
* Precomputes allowed vocabulary token IDs per DFA state and applies `-inf` logit masking before token sampling to guarantee 100% syntactically valid JSON outputs.

---

## 7. Phased Implementation Roadmap & Verification Gates

Build strictly in this order. Complete the Verification Gate before starting the next phase.

### Phase 1: Shared Core + Ultra-Low-Memory Embedding & Reranker Engine
* **Build:** `pyproject.toml`, `core/config.py`, `core/tokenizer.py`, `core/weight_loader.py`, `core/layers.py` (Encoder blocks), `scheduler/pooling_batcher.py`, `runners/pooling_runner.py`.
* **Models:** `BAAI/bge-small-en-v1.5` (Bi-Encoder) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (Reranker).
* **Verification Gate (`tests/test_pooling_parity.py`):**
  * Cosine similarity $\ge 0.999$ against reference Hugging Face `SentenceTransformers` outputs.
  * Peak RSS RAM $< 250\text{ MB}$ during concurrent batch inference.

### Phase 2: Naked Autoregressive Decoder + Paged KV-Cache
* **Build:** Decoder layers (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`), `memory/block_manager.py`, `scheduler/sequence.py`, `runners/decoder_runner.py` (single-sequence & batched paged scatter/gather).
* **Models:** `HuggingFaceTB/SmolLM2-135M` $\rightarrow$ `Qwen/Qwen2.5-0.5B-Instruct`.
* **Verification Gate (`tests/test_decoder_parity.py`):**
  * Greedy decoding (`temperature=0.0`) produces **100% token-for-token identical** output to reference Hugging Face `transformers` over 128 generated tokens.

### Phase 3: Continuous Batching, Radix Prefix Cache & Unified Engine Loop
* **Build:** `memory/radix_cache.py`, `scheduler/decoder_scheduler.py` (preemption + iteration-level scheduling), `engine.py` (unified background tick loop coordinating `PoolingRunner` and `DecoderRunner`).
* **Verification Gate (`tests/test_block_manager.py`):**
  * Stress test with 16 concurrent mixed-length requests under an artificially tight KV-cache block budget (forcing preemption & recovery without crashing or leaking blocks: `num_free_blocks == total_blocks` after completion).
  * Verify Radix Cache hit reduces TTFT by $>70\%$ on repeated 1,000-token prefixes.

### Phase 4: Production Server, Constrained Decoding, C++ Kernels & Benchmarks
* **Build:**
  * `server.py`: FastAPI OpenAI-compatible endpoints (`/v1/chat/completions` with SSE streaming, `/v1/embeddings`, `/v1/rerank`, `/metrics`).
  * `constrained/fsm_masker.py`: Structured JSON logit processor (`tests/test_fsm_masker.py`).
  * `csrc/quantized_linear.cpp` & `csrc/paged_kv_gather.cpp`: `pybind11` C++17 + OpenMP hot kernels.
  * `benchmarks/bench_embeddings.py` & `benchmarks/bench_llm.py`: Automated plots comparing Throughput, Peak RSS RAM, TTFT, TPOT, and Goodput against naive PyTorch baselines.

---

## 8. Starter Prompt for Your Coding Session

Paste this prompt into your AI IDE once `plan.md` is saved in your root folder:

> *"Read `plan.md` carefully. We are starting **Phase 1**. First, create `pyproject.toml` and implement `omniserve/core/config.py`, `omniserve/core/tokenizer.py`, and `omniserve/core/weight_loader.py` with zero-copy `safetensors` `mmap` loading. Strictly follow all architectural constraints in `plan.md`."*