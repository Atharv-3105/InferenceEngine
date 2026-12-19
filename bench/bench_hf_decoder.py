import argparse
import torch 
from transformers import AutoModelForCausalLM
from bench.common_timing import peak_rss_mb, save_results, time_decode

class HFRunner:
    """ 
        Adapts a HF model to our (prefill, step) interface of time_decode
    """
    def __init__(self,model):
        self.model = model 
        self.past = None 

    @torch.inference_mode()
    def prefill(self, ids: torch.Tensor) -> int:
        #ids[Node] adds the batch dimension huggingFace expects
        #logits_to_keep = 1 means only compute the logits for the last position
        out = self.model(input_ids = ids[None], use_cache = True, logits_to_keep = 1)
        self.past = out.past_key_values 
        return int(out.logits[0, -1].argmax())

    @torch.inference_mode()
    def step(self, tok: int) -> int:
        out = self.model(input_ids = torch.tensor([[tok]]), past_key_values = self.past, use_cache = True)
        self.past = out.past_key_values 
        return int(out.logits[0,-1].argmax())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required = True)
    p.add_argument("--threads", type = int, default = torch.get_num_threads())
    p.add_argument("--dtype", choices = ["float32", "bfloat16"], default = "float32")
    p.add_argument("--prompt-lens", type = int, nargs = "+", default = [128, 512, 1024, 4096])
    p.add_argument("--new-tokens", type = int, default = 64)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype = getattr(torch, args.dtype))
    model.eval()
    runner = HFRunner(model)

    rows = []
    for length in args.prompt_lens:
        row = time_decode(runner.prefill, runner.step, length, args.new_tokens, model.config.vocab_size)
        print(row)
        rows.append(row)

    save_results(f"hf_encoder_{args.dtype}_t{args.threads}", {
        "engine": "transformers",
        "dtype": args.dtype,
        "threads": args.threads,
        "peak_rss_mb":round(peak_rss_mb(), 1),
        "rows": rows,
    })


if __name__ == "__main__":
    main()