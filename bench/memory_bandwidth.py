import argparse 
import statistics
import time 

import torch 

QWEN3_PARAMS = 596e6
#Qwen has 8 KV Heads, 128 as HEAD_DIM, 28 Layers, in Fp32 means 4 bytes ~= 229376 Bytes which is 224 KBs
QWEN3_KV_BYTES_PER_TOKEN = 28 * 2 * 4 * 8 * 128

def measure_bandwidth(size_mb: int, repeats: int) -> dict[str, float]:
    n = size_mb * 1024 * 1024 // 4 #We are considering FP32 elements
    a = torch.ones(n)
    b = torch.ones(n)
    c = torch.ones(n)

    #Warm-UP: First run of freshly allocated memory triggers page faults
    c.copy_(a)
    torch.add(a, b, out = c)

    copy_times, add_times = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c.copy_(a)
        copy_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        torch.add(a, b, out = c)
        add_times.append(time.perf_counter() - t0)

    #We take Median because taking min is a lucky run, mean is skewed by one slow run
    copy_gbs = (2 * n * 4) / statistics.median(copy_times) /1e9
    add_gbs = (3 * n * 4) / statistics.median(add_times) / 1e9
    return {
        "copy_GBps": copy_gbs,
        "add_GBps": add_gbs
    }

def print_roofline(params: float, bandwidth_gbs: float, context: int, kv_bytes_per_token: int) -> None:
    formats = {
        "fp32": 4.0,
        "bf16": 2.0,
        "int8(per-channel)": 1.0,           # row scales are negligible
        "int4(group 128)": 0.5 + 4 / 128,   # 4 bits + 1 FP32 scale per 128 weights 
    }

    kv_gb = context * kv_bytes_per_token / 1e9
    print(f"\nDecode ceiling: {params / 1e6:.0f}M params, context {context} (KV {kv_gb:.2f}GB/step), bandwidth {bandwidth_gbs:.1f} GB/s")
    for name, byte_per_weight in formats.items():
        gb_per_token = params * byte_per_weight / 1e9 + kv_gb
        print(f"    {name:20s} {gb_per_token:6.2f} GB/token --> max {bandwidth_gbs / gb_per_token:6.1f} tok/s")



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type = int, default = torch.get_num_threads())
    p.add_argument("--size-mb", type = int, default = 1024, help = "per array;must be larger than L3 cache")
    p.add_argument("--repeats", type = int, default = 10)
    p.add_argument("--params", type = float, default = QWEN3_PARAMS)
    p.add_argument("--context", type = int, default = 0, help = "tokens already in the KV Cache")
    p.add_argument("--kv-bytes-per-token", type = int, default = QWEN3_KV_BYTES_PER_TOKEN)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    r = measure_bandwidth(args.size_mb, args.repeats)
    print(f"Threads = {args.threads} copy = {r["copy_GBps"]:.1f} GB/s add = {r["add_GBps"]:.1f} GB/s")
    print_roofline(args.params, r["add_GBps"], args.context, args.kv_bytes_per_token)

if __name__ == "__main__":
    main()