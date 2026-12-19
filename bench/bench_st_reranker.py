import argparse 
import time 
import torch 
from sentence_transformers import CrossEncoder
from bench.common_timing import make_texts, peak_rss_mb, save_results

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required = True)
    p.add_argument("--threads", type = int, default = torch.get_num_threads())
    p.add_argument("--n", type = int, default = 128, help = "number of (query, document) pairs")
    p.add_argument("--batch-sizes", type = int, default = [1, 8, 32], nargs = "+")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = CrossEncoder(args.model, device = "cpu")

    #One query against many documents, 
    query = "how does a KV cache speed up decoding"
    pairs = [(query, doc) for doc in make_texts(args.n, seed = 1)]

    model.predict(pairs[:8], batch_sizes = 8)
    rows = []

    for bs in args.batch_sizes:
        t0 = time.perf_counter()
        model.predict(pairs, batch_size = bs)
        dt = time.perf_counter() - t0
        row = {"batch_size": bs, "pairs_per_sec": round(args.n / dt, 2)}
        print(row)
        rows.append(row)

    save_results(f"st_reranker_t{args.threads}", {
        "engine": "Sentence-Transformers-CrossEncoder",
        "model": args.model,
        "threads": args.threads,
        "n_pairs": args.n,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "rows": rows,
    })


if __name__ == "__main__":
    main()