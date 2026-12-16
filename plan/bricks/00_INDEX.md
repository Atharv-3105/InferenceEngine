# OmniServe: Brick-by-Brick Build Guide

Every phase of `../omniserve_master_engineering_plan.md` is broken into **bricks**. A brick is one sitting of work (2–5 hours) that ends with something you can run and check.

**Final model lineup:** chat = `Qwen/Qwen3-0.6B`; embeddings = `BAAI/bge-m3`; reranker = `BAAI/bge-reranker-v2-m3`; second embedding family = `Qwen/Qwen3-Embedding-0.6B`. Phase 2 adds `Qwen2.5-0.5B-Instruct` and `SmolLM2-360M-Instruct` for decoder breadth.

Each brick file has the same shape:

1. **Why this brick exists**: the problem it solves in the engine.
2. **Theory**: the ideas you need, with worked numbers on our real models. Read it before you type any code.
3. **Code**: the complete code for the brick. **Type it yourself**; don't paste it. Typing is where you catch the lines you don't understand. The comments explain *why* each step is there, not just what it does.
4. **Run it**: how to see it working.
5. **Check yourself**: questions you should be able to answer without looking. If you can't, re-read the theory. These are the questions an interviewer will ask.

Tests are written only where a bug would be silent and expensive: parity with reference models, memory leaks, scheduler correctness and API behaviour. They're mostly end-to-end.

---

## Status

| Phase | File | State |
| :--- | :--- | :--- |
| 0. Baselines and harness | `phase0_baselines.md` | Written |
| 1. One decoder, end to end (Qwen3-0.6B) | `phase1_first_decoder.md` | Written |
| 2. Model-agnostic decoder | `phase2_model_agnostic.md` | Outline below; full bricks written after Phase 1 is built, so they match *your* code |
| 3. Paged KV, batching, prefix cache | `phase3_paged_batching.md` | Outline below |
| 4. Embeddings and reranking | `phase4_embeddings.md` | Outline below |
| 5. Unified scheduler + server | `phase5_server.md` | Outline below |
| 6. Profiling + one C++ kernel | `phase6_kernel.md` | Outline below |
| 7. Benchmarks, write-up, dogfooding | `phase7_writeup.md` | Outline below |

---

## Phase 0: Baselines and harness

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 0.1 | Repo skeleton, venv, CPU torch, model downloads | What is inside a Hugging Face model folder and what each file is for | – |
| 0.2 | Memory bandwidth meter + roofline calculator | Why decode speed is set by RAM bandwidth (weights + KV), not FLOPs; the ceiling on tokens/s for your machine | – |
| 0.3 | Decoder timing harness + HF baseline | TTFT vs TPOT, prefill vs decode, how to time honestly | – |
| 0.4 | Embedding + reranker baselines (sentence-transformers) | Why encoder batches are compute-bound; throughput vs batch size; where RAM goes | – |
| 0.5 | llama.cpp baseline + results doc | Reading `llama-bench` output; fair comparisons | – |

## Phase 1: One decoder, end to end (Qwen3-0.6B)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 1.1 | `config.py` | Every number in `config.json` and how it sets tensor shapes (incl. explicit `head_dim`) | – |
| 1.2 | `loader.py` + safetensors inspector | The safetensors byte format, mmap, dtypes, `nn.Linear` weight layout | – |
| 1.3 | `tokenizer.py` with chat templates | Special tokens, chat templates, thinking mode, why a wrong template silently ruins outputs | in 1.8 |
| 1.4 | `layers.py`: RMSNorm, RoPE, SwiGLU | The maths of each, including the "rotate half" layout HF uses | in 1.8 |
| 1.5 | Attention with QK-norm, GQA + contiguous KV cache | Q/K/V shapes, QK-norm, causal masking, GQA head sharing, KV cache maths | in 1.8 |
| 1.6 | `models/qwen3.py`: full forward pass | Residual stream, pre-norm, tied LM head | in 1.8 |
| 1.7 | `sampling.py` + `generate.py` | Greedy, temperature, top-k, top-p, stop tokens | in 1.8 |
| 1.8 | **`tests/test_parity_qwen3.py`** | How to prove an implementation is correct against a reference | **Yes, e2e** |
| 1.9 | Benchmark vs Phase 0 baseline | Reading your first gap to HF and llama.cpp | – |

## Phase 2: Model-agnostic decoder (outline)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 2.1 | Diff the configs and checkpoints of Qwen3, Qwen2.5 and SmolLM2 | What actually differs between "Llama-style" models | – |
| 2.2 | Config flags: QKV bias, QK-norm, derived vs explicit `head_dim`, Llama-3 `rope_scaling`, tied/untied head | Each variation and why its authors added it | – |
| 2.3 | `registry.py` + weight-name maps; `qwen3.py` → `llama_family.py` | Registry pattern done minimally, extracted from real differences | – |
| 2.4 | **`tests/test_parity_matrix.py`** (parametrised over all decoders) | One test that proves "swap by config" | **Yes, e2e** |

## Phase 3: Paged KV, continuous batching, prefix caching (outline)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 3.1 | Flattened ("varlen") batch layout | Why engines pack many sequences into one token dimension instead of padding | – |
| 3.2 | `kv/block_manager.py` | Paging, borrowed from OS virtual memory: block tables, free lists, ref counts | – |
| 3.3 | Attention over block tables with an explicit offset causal mask | The `is_causal` trap with chunked prefill; gather cost | – |
| 3.4 | `Sequence` state machine + continuous-batching scheduler with chunked prefill | Iteration-level scheduling (Orca), why it beats static batching | – |
| 3.5 | Preemption by recompute | Swap vs recompute trade-off | – |
| 3.6 | `kv/prefix_cache.py` (hash chains, LRU) | Why hashing (parent, block) works; correctness of sharing | – |
| 3.7 | `engine.py` step loop | Engine/scheduler split | – |
| 3.8 | **`tests/test_engine_stress.py`**, **`tests/test_batch_invariance.py`** | Leak detection, floating-point reduction order | **Yes, integration** |

## Phase 4: Embeddings and reranking (outline)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 4.1 | `models/xlmr_family.py` for bge-m3 | XLM-R vs Llama: bidirectional attention, post-norm, LayerNorm, GELU, learned positions and RoBERTa's `padding_idx` offset | – |
| 4.2 | Length-sorted token-budget batcher | Padding waste and the `len²` cost of attention at 8K context; why sentence-transformers already sorts | – |
| 4.3 | `pooling.py`: CLS / last-token pooling, normalise, Matryoshka, int8/binary outputs | Why Matryoshka truncation only works on models trained for it | – |
| 4.4 | Reranker head for bge-reranker-v2-m3 | Bi-encoder vs cross-encoder retrieval; why rerankers are expensive | – |
| 4.5 | Qwen3-Embedding-0.6B through the decoder prefill path | Decoder embedders, last-token pooling, EOS appending, query instructions, "architecture ≠ task" | – |
| 4.6 | Dynamic W8A8 for encoder batches (+ W8A16/W4A16 weight packing for decode) | Compute-bound vs memory-bound quantisation; per-channel vs group-wise scales; INT4 packing | – |
| 4.7 | **`tests/test_embedding_parity.py`** + retrieval-quality eval script | Parity at FP32; measuring quantisation damage | **Yes, e2e** |

## Phase 5: Unified scheduler + server (outline)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 5.1 | Engine thread ↔ asyncio bridge | GIL, why torch ops release it, `call_soon_threadsafe` | – |
| 5.2 | Unified tick budget (decode > prefill > embed/rerank) | Scheduling policy as an explicit, testable rule | – |
| 5.3 | OpenAI-compatible API: chat SSE, completions, embeddings, rerank, models | SSE wire format; incremental detokenisation (split UTF-8) | – |
| 5.4 | Prometheus metrics | Histograms vs gauges; what to expose | – |
| 5.5 | **`tests/test_server_e2e.py`** using the official `openai` client | Black-box API testing | **Yes, e2e** |
| 5.6 | Contention benchmark | Measuring tail latency under interference | – |

## Phase 6: Profiling + one C++ kernel (outline)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 6.1 | Profiles with py-spy (+ VTune, or `perf` in WSL2) | Reading flame graphs; Python overhead vs kernel time | – |
| 6.2 | Per-op roofline | Achieved GB/s per op vs your measured bandwidth | – |
| 6.3 | C++ extension build pipeline | `torch.utils.cpp_extension`, MSVC vs GCC, OpenMP | – |
| 6.4 | The kernel the profile picks: W4A16/W8A16 GEMV *or* paged decode attention | SIMD (AVX2), cache blocking, threading | – |
| 6.5 | **`tests/test_kernel.py`** vs Python reference | Tolerances for reduced-precision kernels | **Yes** |

## Phase 7: Benchmarks, write-up, dogfooding (outline)

| Brick | You build | You learn | Test? |
| :--- | :--- | :--- | :--- |
| 7.1 | Final benchmark runs under the fairness rules | Controlled experiments | – |
| 7.2 | `docs/BENCHMARKS_AND_ANALYSIS.md` | Explaining results with a roofline | – |
| 7.3 | ArXivMind on OmniServe | The engine under a real workload | – |
