# OmniServe: Benchmarks and Analysis

Phase 0 baselines, measured 2026-12-19. All runs use **4 threads** on the same machine.

## 1. Hardware and software

| Item | Value |
| :--- | :--- |
| CPU | Intel Core i7-10610U (Comet Lake, laptop), 4 cores / 8 threads, 1.8 GHz base |
| SIMD | AVX2 + FMA: yes · AVX-512: no · AVX-VNNI / AVX512-VNNI: no |
| RAM | 16 GB DDR4, two 8 GB DIMMs (one rated 3200, one 2667), running dual-channel at 2667 MT/s |
| Theoretical bandwidth | 2 channels × 8 bytes × 2667 MT/s = **42.7 GB/s** |
| Theoretical fp32 compute | 4 cores × 2 FMA units × 8 lanes × 2 FLOPs × ~3.0 GHz sustained ≈ **~380 GFLOP/s** (clock under sustained load is an estimate) |
| OS | Windows 11 Pro |
| Python / torch / transformers | 3.14.5 / 2.15.0+cpu / 5.27.1 |
| sentence-transformers / tokenizers / safetensors | 6.3.0 / 0.23.3 / 0.8.0 |
| llama.cpp | Microsoft Store "Llama" app 0.16.0, llama.cpp build 12970 (commit `2d4f84836`), run CPU-only (`-ngl 0 -dev none`) |

### Achievable memory bandwidth

Different ways of measuring gave different answers:

| Method | Threads | GB/s |
| :--- | :--- | :--- |
| `bench/memory_bandwidth.py`, torch `copy_` (2N convention) | 1 / 4 | 12.3 / 11.9 |
| `bench/memory_bandwidth.py`, torch `add` (3N) | 4 | 12.4 |
| torch `sum()` on a 512 MB tensor (read-only) | 4 / 8 | 15.3 / 18.0 |
| torch fp32 GEMV, 8192 × 16384 matrix (512 MB) | 4 | **18.0** |
| llama.cpp f16 decode, implied (19.68 tok/s × 1.19 GB/token) | 4 | **23.5** |

**`memory_bandwidth.py` underestimates this machine.** PyTorch's element-wise kernels barely speed up with more threads here (12.3 GB/s on 1 thread, 11.9 on 4), and a copy also pays for write-allocate traffic that isn't counted. A real engine went *faster* than the "ceiling" it measured, which proves the ceiling was wrong. From here on we use two numbers:

- **18 GB/s** — what a PyTorch GEMV actually reaches. This is the realistic ceiling for OmniServe while it runs on plain PyTorch ops.
- **23.5 GB/s** — the best observed (llama.cpp f16). This is a lower bound on what the hardware allows; the theoretical 42.7 GB/s is not reachable on this laptop.

## 2. Roofline for Qwen3-0.6B decode

Bytes read per decoded token = all multiplied weights (28 layers + output head = 596M) + KV cache at the current context. The token-embedding table is only row-looked-up, so it doesn't count.

| Weight format | Bytes/weight | GB/token (ctx 0) | Ceiling @ 18 GB/s | Ceiling @ 23.5 GB/s |
| :--- | :--- | :--- | :--- | :--- |
| fp32 | 4 | 2.38 | 7.5 tok/s | 9.9 tok/s |
| bf16 / f16 | 2 | 1.19 | 15.1 | 19.7 |
| int8 (Q8_0: 32 int8 + one f16 scale) | 1.0625 | 0.63 | 28.4 | 37.1 |
| int4 (ours: group 128, fp32 scale) | 0.53 | 0.32 | 56.8 | 74.2 |

KV cache at 4,096 tokens of context adds **0.94 GB per step in fp32** (our engine) or **0.47 GB in f16** (llama.cpp's default).

## 3. Decoder baselines (Qwen3-0.6B, 4 threads)

| Engine | Format | KV | TTFT@512 (ms) | TPOT @ ctx≈0–128 (ms) | Decode tok/s @ ctx≈0–128 | Decode tok/s @ 4096 | Peak RSS (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| transformers | fp32 | fp32 | 3,240 | 178.8 | **5.59** | 2.15 | 5,104 |
| llama.cpp | f16 | f16 | 2,719 (pp512 = 188 tok/s) | 50.8 | **19.68** | 5.33 | 2,347 |
| llama.cpp | Q8_0 | f16 | 5,093 (pp512 = 101 tok/s) | 33.5 | **29.86** | 6.09 | 1,772 |
| llama.cpp | Q4_0 | f16 | 4,118 (pp512 = 124 tok/s) | 26.3 | **37.98** | 6.44 | 1,755 |

Notes:
- HF's "ctx 128" row is TPOT after a 128-token prompt; llama.cpp's is from an empty cache. At these lengths the difference is negligible.
- HF TTFT at other prompt lengths: 128 → 1,079 ms · 1,024 → 9,019 ms · 4,096 → 52,172 ms.
- llama.cpp pp512 at depth 4,096: f16 48 · Q8_0 45 · Q4_0 54 tok/s.
- The HF result file is named `hf_encoder_float32_t4.json` by mistake; it holds the **decoder** results. Rename it, or fix the name in `bench_hf_decoder.py`.

### Model files

| GGUF | File size | Note |
| :--- | :--- | :--- |
| f16 (converted ourselves) | 1,509 MB | 751.6M weights: includes a duplicate `output.weight` |
| Q8_0 (`llama quantize`) | 805 MB | 751.6M × 1.0625 bytes; all tensors Q8_0 |
| Q4_0 (`llama quantize`) | 469 MB | Output head kept at Q6_K: 440.5M × 0.5625 + embedding at Q4_0 + head at Q6_K matches 463 MB exactly |

**Duplicate tied head.** Qwen3-0.6B ties its output head to the embedding table, but the checkpoint *also* stores `lm_head.weight`, and the converter kept it as a separate `output.weight`. It's 155.6M extra weights in the file (+311 MB at f16). Decode speed isn't affected, because the head is one matrix read per token whichever copy is used, but file size and RAM are. The official Q8_0 (639 MB) leaves it out. Cross-check: re-download the official file into `models/gguf/official/` and benchmark it next to ours.

## 4. Embedding and reranking baselines (4 threads)

| Engine | Model | Batch | Texts or pairs/s | Tokens/s | Achieved GFLOP/s | Peak RSS (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| sentence-transformers | bge-m3 | 1 | 2.26 | 166.5 | 101.0 | 2,587 |
| sentence-transformers | bge-m3 | 8 | **2.51** | **185.3** | **112.4** | |
| sentence-transformers | bge-m3 | 32 | 2.18 | 160.6 | 97.4 | |
| CrossEncoder | bge-reranker-v2-m3 | 1 | **3.50** | – | – | 3,601 |
| CrossEncoder | bge-reranker-v2-m3 | 8 | 2.45 | – | – | |
| CrossEncoder | bge-reranker-v2-m3 | 32 | 1.37 | – | – | |

128 synthetic texts (9,438 tokens, ~74 tokens per text on average); achieved GFLOP/s counts linear layers only.

## 5. Observations

1. **Decode is bandwidth-bound, and the engines differ in how much bandwidth they use.** llama.cpp f16 reaches ~23.5 GB/s effective. HF fp32 reaches 5.59 × 2.38 = **13.3 GB/s**: 74% of the PyTorch-GEMV ceiling and 57% of the best observed. Half of HF's gap to llama.cpp f16 (3.5×) comes from reading twice the bytes (fp32 vs f16); the rest is how efficiently each one streams them.
2. **Quantization speeds up decode, but less each step.** Q8_0 is 1.5× faster than f16 (bytes dropped 1.9×) and reaches 80% of its 37 tok/s ceiling. Q4_0 is only 1.27× faster than Q8_0, reaching ~61% of its ceiling (it reads ~375 MB per token including the Q6_K head). Without VNNI, unpacking 4-bit weights costs enough compute on 4 cores that Q4_0 decode is no longer purely memory-bound.
3. **Quantization makes prefill *slower* on this CPU.** pp512: f16 188 tok/s, Q4_0 124, Q8_0 101. Prefill is compute-bound, and the quantized formats add dequantization work without saving any FLOPs. This supports ADR-07: weight-only quantization is a decode optimization; compute-bound work needs int8 *arithmetic*, which this CPU lacks fast instructions for (no VNNI).
4. **Long-context decode is far slower than bandwidth predicts. This is the most important finding.** Going from 0 to 4,096 tokens of context should cost llama.cpp f16 1.19 → 1.66 GB per token, about 1.4× slower. Measured: 19.68 → 5.33 tok/s, **3.7× slower**. HF fp32: predicted 1.4×, measured **2.6×**. At long context, the attention implementation, not memory bandwidth, is the bottleneck, and the gap between formats nearly disappears (5.3 / 6.1 / 6.4 tok/s). This points the Phase 6 kernel choice towards **paged decode attention**, not GEMV.
5. **HF prefill is respectable.** ~158 tok/s at 512 tokens ≈ 1.19 GFLOP/token × 158 ≈ **190 GFLOP/s, about half of peak**. llama.cpp f16 prefill is only 1.2× faster. TTFT at 4,096 tokens (52 s) is dominated by quadratic attention.
6. **bge-m3 runs at ~25–30% of peak compute, and batch size barely matters.** Even at batch size 1 each text is a ~74-row GEMM, so the cores already have work. 100–112 GFLOP/s is about half of what HF reaches on Qwen3 prefill, so there is room in the encoder path.
7. **The reranker gets *slower* with bigger batches** (3.5 → 2.45 → 1.37 pairs/s), and peak RSS is higher (3.6 GB). The likely cause is padding: if `CrossEncoder.predict` doesn't sort pairs by length, every batch is padded to its longest pair, and texts here vary from 3 to 250 words. This is exactly what OmniServe's length-sorted token-budget batching (Phase 4) is for. Check `CrossEncoder.predict`'s source to confirm before claiming it.
8. **Memory.** HF needs 5.1 GB for a 2.4 GB fp32 model at 4K context (KV cache, attention buffers, framework overhead). llama.cpp needs 1.8–2.3 GB, of which roughly 1.2 GB is KV cache and compute buffers sized for ~4.7K tokens.

### What OmniServe has to beat, and what it can realistically reach on plain PyTorch

- **Phase 1 (fp32):** HF's 5.59 tok/s; ceiling ~7.5 tok/s at 18 GB/s.
- **Phase 4/6 (int8/int4 weights):** ceilings ~28 / ~57 tok/s at 18 GB/s. Getting near those needs the Phase 6 kernel, because PyTorch has no fast int4 GEMV on this CPU.
- **Long context:** the biggest gap in every engine tested. That's the target for the paged-attention work.
