"""Paired per-question comparisons between GSM8K evaluations (no GPU needed).

  python3 csd3/paired_compare.py RUN_A STEP_A RUN_B STEP_B   A against B
  python3 csd3/paired_compare.py RUN STEP --maj8             against the base model's 8-vote majority
  python3 csd3/paired_compare.py RUN STEP PREVIOUS_STEP      answer flips within one run

Questions are matched on their text (the test set has one duplicated question,
so 1319 are compared).  The p-value is a two-sided exact sign test on the
questions where the two sides disagree.
"""

import glob
import json
import math
import os
import sys

ROOT = os.environ.get("DTTRL_RUNS", "/rds/project/rds-ANp1r5rmWwQ/rc-cao1/runs/dttrl")
PROBE = os.path.join(ROOT, "probe_results/models_LLaDA-8B-Instruct/"
                           "gsm8k-test_len256_block1_t0.6_n8_q1319/probe_details.jsonl")


def load_eval(run, step, tag="gsm8k.256.32.t0.0"):
    pattern = os.path.join(ROOT, "eval_results", run, f"ckpt-{int(step):06d}.{tag}", "*", "per_question.rank*.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no per-question records match {pattern}")
    correct = {}
    for path in files:
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                correct[record["problem"]] = bool(record["correct"])
    return correct


def load_maj8():
    correct = {}
    with open(PROBE) as handle:
        for line in handle:
            record = json.loads(line)
            correct[record["question"]] = bool(record["metrics"]["majority_is_correct"])
    return correct


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(name_a, a, name_b, b):
    shared = sorted(set(a) & set(b))
    only_a = sum(a[q] and not b[q] for q in shared)
    only_b = sum(b[q] and not a[q] for q in shared)
    print(f"{name_a}: {sum(a[q] for q in shared)}/{len(shared)}   {name_b}: {sum(b[q] for q in shared)}/{len(shared)}")
    print(f"  only {name_a} right: {only_a}   only {name_b} right: {only_b}   "
          f"sign test p = {sign_test(only_a, only_b):.4f}")


def main(argv):
    if len(argv) == 4:
        compare(f"{argv[0]}@{argv[1]}", load_eval(argv[0], argv[1]), f"{argv[2]}@{argv[3]}", load_eval(argv[2], argv[3]))
    elif len(argv) == 3 and argv[2] == "--maj8":
        compare(f"{argv[0]}@{argv[1]}", load_eval(argv[0], argv[1]), "base Maj@8", load_maj8())
    elif len(argv) == 3:
        compare(f"step {argv[1]}", load_eval(argv[0], argv[1]), f"step {argv[2]}", load_eval(argv[0], argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
