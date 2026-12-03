#!/usr/bin/env python3
"""Collect the numbers needed to write up the runs into a few small files.

Scans a runs directory (default: the project's runs/dttrl) and writes, into
<runs>/export/:

* evals.csv        one row per finished evaluation (run, checkpoint, dataset
                   tag, correct, total, accuracy)
* train_steps.csv  one row per optimizer step of every training log (reward,
                   gradient norm, dynamic-sampling counters, ...)
* groups.csv       per training step, statistics of the rollout groups that
                   rank 0 logged: how many were contested, how many passed an
                   absolute-majority gate, and how often the pseudo-label was
                   right in each case (uses the reference answer, so this is
                   an analysis quantity, not something the method sees)
* summary.md       the tables above in readable form

Standard library only; runs on a login node.

Usage: python3 csd3/export_results.py [runs_dir]
"""

import csv
import glob
import os
import re
import sys
from collections import defaultdict

DEFAULT_RUNS = "/rds/project/rds-ANp1r5rmWwQ/rc-cao1/runs/dttrl"

ACC_RE = re.compile(r"Accuracy:\s*(\d+)\s*/\s*(\d+)\s*=\s*([0-9.]+)%")
STEP_RE = re.compile(r"^\[Step (\d+)/(\d+)\] reward=")
STEP_TAG_RE = re.compile(r"^\[Step (\d+)/(\d+)\] \[Group")
KV_RE = re.compile(r"([A-Za-z_><.0-9]+)=([-+0-9.eE]+)(?=,|$|\s)")
GROUP_RE = re.compile(
    r"best_answer_ratio: ([0-9.]+) \| correct_answer_number: (\d+) \| best_is_correct: (\d)"
)
ALL_NUM_RE = re.compile(r"all_answer_num: (\d+)")


def collect_evals(runs):
    rows = []
    for path in sorted(glob.glob(os.path.join(runs, "eval_results", "*", "*.log"))):
        run = os.path.basename(os.path.dirname(path))
        name = os.path.basename(path)[: -len(".log")]
        # <checkpoint>.<tag>.<length>.<block>.t<temperature>
        match = re.match(r"(.+)\.([A-Za-z0-9-]+)\.(\d+)\.(\d+)\.t([0-9.]+)$", name)
        if not match:
            continue
        checkpoint, tag, length, block, temperature = match.groups()
        accuracy = None
        with open(path, errors="replace") as handle:
            for line in handle:
                found = ACC_RE.search(line)
                if found:
                    accuracy = found
        if accuracy is None:
            continue
        rows.append({
            "run": run, "checkpoint": checkpoint, "dataset": tag,
            "gen_length": length, "block": block, "temperature": temperature,
            "correct": int(accuracy.group(1)), "total": int(accuracy.group(2)),
            "accuracy": float(accuracy.group(3)),
        })
    return rows


def checkpoint_step(name):
    match = re.search(r"ckpt-(\d+)", name)
    return int(match.group(1)) if match else 0


def collect_training(runs):
    step_rows, group_rows = [], []
    for path in sorted(glob.glob(os.path.join(runs, "*.log"))):
        run = os.path.basename(path)[: -len(".log")]
        current_step = None
        per_step = defaultdict(lambda: defaultdict(float))
        with open(path, errors="replace") as handle:
            for line in handle:
                if line.startswith("[Step "):
                    tag = STEP_TAG_RE.match(line)
                    if tag:
                        current_step = int(tag.group(1))
                        continue
                    done = STEP_RE.match(line)
                    if done:
                        row = {"run": run, "step": int(done.group(1))}
                        for key, value in KV_RE.findall(line):
                            try:
                                row[key] = float(value)
                            except ValueError:
                                pass
                        step_rows.append(row)
                    continue
                if current_step is None or not line.startswith("diversity|"):
                    continue
                found = GROUP_RE.search(line)
                size = ALL_NUM_RE.search(line)
                if not found or not size:
                    continue
                n = int(size.group(1))
                votes = round(float(found.group(1)) * n)
                correct_rollouts = int(found.group(2))
                label_ok = int(found.group(3))
                stats = per_step[current_step]
                stats["groups"] += 1
                stats["rollouts"] += n
                stats["correct_rollouts"] += correct_rollouts
                stats["label_ok"] += label_ok
                if votes < n:
                    stats["contested"] += 1
                    stats["contested_label_ok"] += label_ok
                if n // 2 + 1 <= votes < n:
                    stats["majority_gate"] += 1
                    stats["majority_gate_label_ok"] += label_ok
        for step in sorted(per_step):
            stats = per_step[step]
            group_rows.append({
                "run": run, "step": step,
                "groups_logged": int(stats["groups"]),
                "rollout_acc": 100 * stats["correct_rollouts"] / max(stats["rollouts"], 1),
                "label_acc_all": 100 * stats["label_ok"] / max(stats["groups"], 1),
                "contested": int(stats["contested"]),
                "label_acc_contested": 100 * stats["contested_label_ok"] / max(stats["contested"], 1),
                "majority_gate": int(stats["majority_gate"]),
                "label_acc_majority_gate": 100 * stats["majority_gate_label_ok"] / max(stats["majority_gate"], 1),
            })
    return step_rows, group_rows


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines]
    return "\n".join(out)


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUNS
    out_dir = os.path.join(runs, "export")
    os.makedirs(out_dir, exist_ok=True)

    evals = collect_evals(runs)
    steps, groups = collect_training(runs)
    write_csv(os.path.join(out_dir, "evals.csv"), evals)
    write_csv(os.path.join(out_dir, "train_steps.csv"), steps)
    write_csv(os.path.join(out_dir, "groups.csv"), groups)

    parts = ["# Results export\n"]
    parts.append("## Evaluations (greedy; accuracy %)\n")
    ordered = sorted(evals, key=lambda r: (r["run"], r["dataset"], checkpoint_step(r["checkpoint"]), r["checkpoint"]))
    parts.append(markdown_table(
        ["run", "checkpoint", "dataset", "correct/total", "accuracy"],
        [[r["run"], r["checkpoint"], r["dataset"], f"{r['correct']}/{r['total']}", f"{r['accuracy']:.2f}"] for r in ordered],
    ))

    parts.append("\n## Training steps\n")
    keys = ["reward", "grad_norm", "sampled_groups", "accepted_groups", "valid_candidate_rate",
            "reused_groups", "gate_rejected_groups", "dlogp_abs"]
    parts.append(markdown_table(
        ["run", "step"] + keys,
        [[r["run"], r["step"]] + [("%g" % r[k]) if k in r else "" for k in keys] for r in steps],
    ))

    parts.append("\n## Pseudo-label quality during training (groups logged by rank 0; uses reference answers)\n")
    parts.append(markdown_table(
        ["run", "step", "groups", "rollout acc", "label acc (all)", "contested", "label acc (contested)",
         "absolute-majority groups", "label acc (absolute majority)"],
        [[g["run"], g["step"], g["groups_logged"], f"{g['rollout_acc']:.1f}", f"{g['label_acc_all']:.1f}",
          g["contested"], f"{g['label_acc_contested']:.1f}", g["majority_gate"],
          f"{g['label_acc_majority_gate']:.1f}"] for g in groups],
    ))
    with open(os.path.join(out_dir, "summary.md"), "w") as handle:
        handle.write("\n".join(parts) + "\n")
    print(f"wrote {out_dir}/summary.md ({len(evals)} evals, {len(steps)} steps, {len(groups)} step-group rows)")


if __name__ == "__main__":
    main()
