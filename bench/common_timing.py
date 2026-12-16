import json 
import random 
import statistics
import time 
from pathlib import Path 
from typing import Callable 

import psutil
import torch 

RESULTS_DIR = Path(__file__).parent / "results"
WORDS = ("inference engine memory bandwidth cache token batch latency throughput model weight tensor kernel machine_learning distributed_Systems deepLearning ai threads").split()


def make_texts(n: int, seed: int = 0):
    """ 
        Function which generates texts with different spread of lengths: some short, some lonh
    """
    rng = random.Random(seed)
    texts = []
    for _ in range(n):
        length = min(250, max(3, int(rng.expovariate(1 / 40))))
        texts.append(" ".join(rng.choice(WORDS) for _ in range(length)))

    return texts

def time_decode(prefill: Callable[[torch.Tensor],  int], step: Callable[[int], int], prompt_len: int, new_tokens: int, vocab_size: int, repeats: int = 3) -> dict:
    g = torch.Generator().manual_seed(0)
    ttfts, tpots = [], []
    for r in range(repeats + 1):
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
        "new_token": new_tokens,
        "ttft_ms": round(statistics.median(ttfts) * 1000, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tok_s": round(1000 / tpot_ms, 2),
    }


def peak_rss_mb() -> float:
    """  
        Function to get the HIGHEST resident memory this process has used so far, 
    """
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        import resource 
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return peak / 1e6

def save_results(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok = True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent = 2))
    return path 
