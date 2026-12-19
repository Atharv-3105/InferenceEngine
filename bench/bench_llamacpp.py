import argparse 
import json 
import shutil 
import subprocess
import time 
import tempfile
import psutil 
from pathlib import Path 
from bench.common_timing import save_results


def tree_rss(process: psutil.Process) -> int:
    """ 
        Function to get the resident memory of a process plau all its descendents 
    """
    total = 0
    for p in [process, *process.children(recursive = True)]:
        try:
            total += p.memory_info().rss 
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass 
    return total 

def run_with_peak_rss(cmd: list[str], poll_s: float = 0.05) -> tuple[str, str, float]:
    """ 
        Function to run a command to completion,
        RETURNS: (stdout, stderr, peak RSS of its process tree in MB)
    """
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(cmd,stdout = out, stderr = err)
        root = psutil.Process(process.pid)
        peak = 0
        while process.poll() is None:
            try:
                peak = max(peak, tree_rss(root))
            except psutil.NoSuchProcess:
                break 
            time.sleep(poll_s)
        process.wait()

        out.seek(0)
        err.seek(0)
        stdout = out.read().decode("utf-8", errors = "replace")
        stderr = err.read().decode("utf-8", errors = "replace")
    if process.returncode != 0:
        tail = "\n".join(stderr.strip().splitlines()[-10:])
        raise RuntimeError(f"benchmark failed (exit {process.returncode}):\n{tail}")
    return stdout, stderr, peak / 1e6

def to_row(r : dict) -> dict:
    n_prompt, n_gen = r.get("n_prompt", 0), r.get("n_gen", 0)
    depth = r.get("n_depth", 0)
    tok_s = r["avg_ts"]

    if n_gen == 0:
        test, extra = f"pp{n_prompt}", {"ttft_ms_equivalent": round(n_prompt / tok_s * 1000, 1)}
    else:
        test, extra = f"tg{n_gen}", {"tpot_ms": round(1000 / tok_s, 2)}

    return {
        "test": test,
        "depth": depth,
        "tokens_per_sec": round(tok_s, 2),
        "stddev_tokens_per_s": round(r.get("stddev_ts", 0.0), 2),
        **extra
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exe", nargs = "+", default = ["llama-bench"], help = "benchmark command")
    p.add_argument("--models", nargs = "+", required = True, help = "GGUF file to benchmark")
    p.add_argument("--threads", type = int, required = True, help = "must match the thread count of the other baselines")
    p.add_argument("--prompt-tokens", type = int, default = 512)
    p.add_argument("--gen-tokens", type = int, default = 128)
    p.add_argument("--depths", type = int, nargs = "+", default = [0, 4096], help ="KV-cache depths to test at; pass 0 if build has no -d flags")
    p.add_argument("--reps", type = int, default = 5)
    args = p.parse_args()

    program = shutil.which(args.exe[0]) or args.exe[0]
    if not Path(program).exists():
        raise SystemExit(f"benchmark program not found: {args.exe[0]}")
    base_cmd = [program, *args.exe[1:]]

    for gguf in map(Path, args.models):
        cmd = [*base_cmd, "-m", str(gguf), "-p", str(args.prompt_tokens), "-n", str(args.gen_tokens), "-t", str(args.threads), "-r", str(args.reps), "-o", "json", "-ngl", "0", "-dev", "none"]
        if args.depths != [0]:
            cmd += ["-d", ",".join(map(str, args.depths))]

        print(f"running {gguf.name}....")
        stdout, _, peak_mb = run_with_peak_rss(cmd)
        records = json.loads(stdout)
        rows = [to_row(r) for r in records]
        for row in rows:
            print("  ", row)

        first = records[0]
        save_results(f"llamacpp_{gguf.stem}_t{args.threads}", {
            "engine": "llama.cpp",
            "model_file": gguf.name,
            "file_size_bytes": gguf.stat().st_size,
            "model_type": first.get("model_type"),
            "model_size_bytes": first.get("model_size"),
            "kv_cache_type": first.get("type_k"),
            "build": first.get("build_commit"),
            "threads": args.threads,
            "peak_rss_mb": round(peak_mb, 1) if peak_mb else None,
            "rows": rows,
        })


if __name__ == "__main__":
    main()