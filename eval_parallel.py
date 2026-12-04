"""eval.py with confidence-threshold parallel decoding.

Takes the same arguments as eval.py plus ``--threshold`` (default 0.9) and
runs the same evaluation, with ``utils.generate_parallel.generate_parallel``
in place of the standard decoder.  ``--steps`` is still accepted (it names
the output directory) but no longer sets the number of forward passes: that
is decided per question by the threshold.

Besides eval.py's outputs this adds the number of forward passes (NFE):

* ``nfe`` in every row of per_question.rank*.jsonl (math tasks),
* parallel_decoding.json next to evaluation_log.json, with the mean over all
  questions and ranks,
* one ``Parallel decoding: ...`` line in the log.

The standard decoder needs ``gen_length`` forward passes per question, so
``gen_length / mean_nfe`` is the speed-up in forward passes.
"""

import argparse
import importlib
import json
import os
import sys

import torch
import torch.distributed as dist

from utils.generate_parallel import generate_parallel


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threshold", type=float, default=0.9)
    own, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    base = importlib.import_module("eval")
    nfes = []
    seen = {}

    def generate(model, prompt, steps, gen_length, block_length, temperature):
        x, stats = generate_parallel(
            model=model, prompt=prompt, gen_length=gen_length, block_length=block_length,
            temperature=temperature, threshold=own.threshold, return_stats=True,
        )
        nfes.append(stats["nfe"])
        return x

    original_save_per_question = base.save_per_question
    original_save_log = base.save_log

    def save_per_question(args, records):
        seen["args"] = args
        # eval.py requires batch size 1: one generate() call per record, in order.
        if len(records) == len(nfes):
            for record, nfe in zip(records, nfes):
                record["nfe"] = nfe
        original_save_per_question(args, records)

    def save_log(args, metrics):
        seen["args"] = args
        original_save_log(args, {"decoding": "confidence_threshold", "threshold": own.threshold, **metrics})

    base.generate = generate
    base.save_per_question = save_per_question
    base.save_log = save_log
    base.main()

    # Every rank reaches this point; nothing before the reduction can fail on
    # one rank only.  (For the code tasks a rank may have decoded a few
    # padding prompts; they are counted too.)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    totals = torch.tensor([float(sum(nfes)), float(len(nfes))], dtype=torch.float64, device=device)
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    if dist.get_rank() == 0:
        mean_nfe = totals[0].item() / max(totals[1].item(), 1.0)
        args = seen.get("args")
        gen_length = getattr(args, "gen_length", None)
        summary = {
            "decoding": "confidence_threshold",
            "threshold": own.threshold,
            "mean_nfe": mean_nfe,
            "questions": int(totals[1].item()),
            "standard_nfe": gen_length,
            "speedup_in_forward_passes": (gen_length / mean_nfe) if gen_length and mean_nfe > 0 else None,
        }
        print(f"Parallel decoding: threshold={own.threshold} mean_nfe={mean_nfe:.2f} "
              f"questions={summary['questions']} standard_nfe={gen_length}")
        try:
            out_dir = base.log_dir(args)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "parallel_decoding.json"), "w") as handle:
                json.dump(summary, handle, indent=2)
        except Exception as error:  # diagnostics only
            print(f"WARNING: could not write parallel_decoding.json: {error}")


if __name__ == "__main__":
    main()
