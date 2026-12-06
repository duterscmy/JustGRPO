"""Score saved code-generation samples with the upstream scorer (CPU only).

Environment workaround, not part of upstream: the container's filelock
(3.30.3) installs an audit hook that raises "os.fork is unsafe while filelock
is changing descriptor ownership" when two threads fork at the same time, which
upstream's 8-thread scoring pool does.  eval.py saves the generated samples
before scoring, so this script scores them with the same function, the same
problem files and the same 3 s timeout, one sample at a time (n_workers=1).

Usage (from the repository root, inside the container):
  python3 score_code_samples.py <humaneval|mbpp> <.../<task>_samples_merged.jsonl>
"""
import json
import os
import sys

from utils.code_exec import evaluate_functional_correctness


def main():
    task, merged_path = sys.argv[1], sys.argv[2]
    problem_file = "datasets/HumanEval.jsonl.gz" if task == "humaneval" else "datasets/mbpp_test.jsonl"
    result = evaluate_functional_correctness(
        input_file=merged_path, problem_file=problem_file,
        is_mbpp=(task == "mbpp"), n_workers=1, timeout=3.0, k=(1,),
    )
    print(f"\n{task}: {result}")
    out_dir = os.path.dirname(merged_path)
    log = {"task": task, "metrics": result, "pass@1": result.get("pass@1"),
           "scored_by": "score_code_samples.py (n_workers=1)", "samples": merged_path}
    with open(os.path.join(out_dir, "evaluation_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved to {out_dir}/evaluation_log.json")


if __name__ == "__main__":
    main()
