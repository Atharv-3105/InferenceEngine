import argparse 
import time 
import torch 
from sentence_transformers import SentenceTransformer
from bench.common_timing import make_texts, peak_rss_mb, save_results

def non_embedding_params(st_model: SentenceTransformer) -> int:
    """ 
        Params that are multiplied per token
    """
    hf_model = st_model[0].auto_model 
    total = sum(p.numel() for p in hf_model.parameters())
    lookup = sum(p.numel() for p in hf_model.embeddings.parameters())
    return total - lookup 

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required = True)
    p.add_argument("--threads", type = int, default = torch.get_num_threads())
    p.add_argument("--n", type = int, default = 128)
    p.add_argument("--batch-sizes", type = int, default = [1, 8, 32], nargs = "+")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = SentenceTransformer(args.model, device = "cpu")
    texts = make_texts(args.n)

    #We need to count real tokens(after truncation to the models' max length) so that we can report token/s and achcieved GFLOP/s 
    max_len = model.max_seq_length
    n_tokens = sum(min(len(ids), max_len) for ids in model.tokenizer(texts)["input_ids"])
    flops_per_token = 2 * non_embedding_params(model)

    model.encode(texts[:16], batch_size = 8)

    rows = []
    for bs in args.batch_sizes:
        t0 = time.perf_counter()
        model.encode(texts, batch_size = bs)
        dt = time.perf_counter() - t0
        row = {"batch_size": bs, "texts_per_sec" : round(args.n / dt, 2), "tokens_per_sec": round(n_tokens / dt, 1), "achieved_gflops": round(n_tokens * flops_per_token / dt / 1e9, 1)}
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
