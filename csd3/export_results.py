#!/usr/bin/env python3
"""Collect the numbers needed to write up the runs into a few small files.

Scans a runs directory (default: the project's runs/dttrl) and writes, into
<runs>/export/:

* evals.csv        one row per finished evaluation (run, checkpoint, dataset
                   tag, correct, total, accuracy)
* train_steps.csv  one row per optimizer step of every training log (reward,
                   gradient norm, dynamic-sampling counters, ...)
* groups.csv       per training step, statistics of the sampled rollout
                   groups: how many were contested, how many passed an
                   absolute-majority gate, and how often the pseudo-label was
                   right in each case (uses the reference answer, so this is
                   an analysis quantity, not something the method sees).
                   Runs that wrote group_stats.rank*.jsonl are counted over
                   all ranks; older runs only have the groups rank 0 printed,
                   which with the rank-sharded data order can be a fixed
                   subset of the questions (a quarter of MATH-500 on 4 GPUs).
* summary.md       the tables above in readable form

Standard library only; runs on a login node.

Usage: python3 csd3/export_results.py [runs_dir]
"""

import csv
import glob
import json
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


def code_task_result(stem):
    """(passed, problems) of a code-task evaluation, or None."""
    for log in glob.glob(os.path.join(stem, "*", "evaluation_log.json")):
        try:
            with open(log) as handle:
                pass_at_1 = json.load(handle).get("pass@1")
            samples = glob.glob(os.path.join(os.path.dirname(log), "*_samples_merged.jsonl"))
            if pass_at_1 is None or not samples:
                continue
            with open(samples[0]) as handle:
                total = len({json.loads(line)["task_id"] for line in handle if line.strip()})
            return round(pass_at_1 * total), total
        except (OSError, ValueError, KeyError):
            continue
    return None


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
            # Code tasks (HumanEval / MBPP) report pass@1 in evaluation_log.json.
            code = code_task_result(path[: -len(".log")])
            if code is None:
                continue
            correct, total = code
            rows.append({
                "run": run, "checkpoint": checkpoint, "dataset": tag + " (pass@1)",
                "gen_length": length, "block": block, "temperature": temperature,
                "correct": correct, "total": total, "accuracy": 100.0 * correct / total,
            })
            continue
        rows.append({
            "run": run, "checkpoint": checkpoint, "dataset": tag,
            "gen_length": length, "block": block, "temperature": temperature,
            "correct": int(accuracy.group(1)), "total": int(accuracy.group(2)),
            "accuracy": float(accuracy.group(3)),
        })
    return rows


def missing_evals(runs, evals):
    """Saved checkpoints that have no result for a dataset their run is evaluated on.

    A failed evaluation job leaves no other trace; one that is still queued
    or running also shows up here until it finishes.
    """
    done = {(r["run"], r["checkpoint"], r["dataset"]) for r in evals}
    rows = []
    for ckpt in sorted(glob.glob(os.path.join(runs, "*", "ckpt-*"))):
        if not os.path.isfile(os.path.join(ckpt, "config.json")):
            continue
        run, name = os.path.basename(os.path.dirname(ckpt)), os.path.basename(ckpt)
        tags = ["math500", "math500-ankner"] if run.startswith("math500") else ["gsm8k"]
        rows += [(run, name, tag) for tag in tags if (run, name, tag) not in done]
    return rows


def checkpoint_step(name):
    match = re.search(r"ckpt-(\d+)", name)
    return int(match.group(1)) if match else 0


def add_group(stats, n, votes, correct_rollouts, label_ok, reward_matches=None):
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
    if reward_matches is not None:
        stats["reward_rollouts"] += n
        stats["reward_matches"] += reward_matches


def read_group_files(run_dir):
    """Per-step statistics over all ranks, or None if the run has no group files.

    A step repeated after a resume starts with a new marker; only the records
    after the last marker of each step are kept.
    """
    paths = sorted(glob.glob(os.path.join(run_dir, "group_stats.rank*.jsonl")))
    if not paths:
        return None
    per_step = defaultdict(lambda: defaultdict(float))
    for path in paths:
        by_step = {}
        with open(path, errors="replace") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if "step_start" in record:
                    by_step[int(record["step_start"])] = []
                elif record.get("step") is not None:
                    by_step.setdefault(int(record["step"]), []).append(record)
        for step, records in by_step.items():
            for record in records:
                rewards, correct = record.get("rewards"), record.get("correct")
                matches = None
                if rewards and correct and len(rewards) == len(correct):
                    matches = sum(int(a == b) for a, b in zip(rewards, correct))
                add_group(per_step[step], int(record["group_size"]), int(record["majority_votes"]),
                          int(record["correct_rollouts"]), int(record["majority_is_correct"]), matches)
    return per_step


def collect_training(runs):
    step_rows, group_rows = [], []
    for path in sorted(glob.glob(os.path.join(runs, "*.log"))):
        run = os.path.basename(path)[: -len(".log")]
        current_step = None
        per_step = defaultdict(lambda: defaultdict(float))
        # A resumed job appends to the same log and repeats the steps after
        # the last saved state.  The repeated pass replaces the earlier one,
        # whose updates were lost with the job.
        run_step_rows = {}
        steps_since_launch = set()
        with open(path, errors="replace") as handle:
            for line in handle:
                if line.startswith("==== ") and " job=" in line:
                    steps_since_launch = set()
                    continue
                if line.startswith("[Step "):
                    tag = STEP_TAG_RE.match(line)
                    if tag:
                        current_step = int(tag.group(1))
                        if current_step not in steps_since_launch:
                            steps_since_launch.add(current_step)
                            per_step.pop(current_step, None)
                        continue
                    done = STEP_RE.match(line)
                    if done:
                        row = {"run": run, "step": int(done.group(1))}
                        for key, value in KV_RE.findall(line):
                            try:
                                row[key] = float(value)
                            except ValueError:
                                pass
                        run_step_rows[row["step"]] = row
                    continue
                if current_step is None or not line.startswith("diversity|"):
                    continue
                found = GROUP_RE.search(line)
                size = ALL_NUM_RE.search(line)
                if not found or not size:
                    continue
                n = int(size.group(1))
                add_group(per_step[current_step], n, round(float(found.group(1)) * n),
                          int(found.group(2)), int(found.group(3)))
        step_rows.extend(run_step_rows[step] for step in sorted(run_step_rows))
        # Steps with group files are counted over all ranks; earlier steps of
        # the same run (before the files existed) only have rank 0's log.
        all_ranks = read_group_files(os.path.join(runs, run)) or {}
        for step in sorted(set(per_step) | set(all_ranks)):
            if step in all_ranks:
                stats, source = all_ranks[step], "all ranks"
            else:
                stats, source = per_step[step], "rank 0"
            group_rows.append({
                "run": run, "step": step, "source": source,
                "groups_logged": int(stats["groups"]),
                "rollout_acc": 100 * stats["correct_rollouts"] / max(stats["rollouts"], 1),
                "label_acc_all": 100 * stats["label_ok"] / max(stats["groups"], 1),
                "contested": int(stats["contested"]),
                "label_acc_contested": 100 * stats["contested_label_ok"] / max(stats["contested"], 1),
                "majority_gate": int(stats["majority_gate"]),
                "label_acc_majority_gate": 100 * stats["majority_gate_label_ok"] / max(stats["majority_gate"], 1),
                "reward_acc": (100 * stats["reward_matches"] / stats["reward_rollouts"]) if stats["reward_rollouts"] else "",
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

    missing = missing_evals(runs, evals)
    if missing:
        parts.append("\n## Checkpoints without an evaluation result (failed, queued or running)\n")
        parts.append(markdown_table(["run", "checkpoint", "dataset"], missing))

    parts.append("\n## Training steps\n")
    keys = ["reward", "grad_norm", "sampled_groups", "accepted_groups", "valid_candidate_rate",
            "reused_groups", "gate_rejected_groups", "dlogp_abs"]
    parts.append(markdown_table(
        ["run", "step"] + keys,
        [[r["run"], r["step"]] + [("%g" % r[k]) if k in r else "" for k in keys] for r in steps],
    ))

    parts.append("\n## Pseudo-label quality during training (uses reference answers; analysis only)\n")
    parts.append("Source 'rank 0' = only the groups printed by rank 0 (can be a fixed subset of the questions); "
                 "'all ranks' = every sampled group. Reward acc = share of rollouts whose reward equals their correctness.\n")
    parts.append(markdown_table(
        ["run", "step", "source", "groups", "rollout acc", "label acc (all)", "contested", "label acc (contested)",
         "absolute-majority groups", "label acc (absolute majority)", "reward acc"],
        [[g["run"], g["step"], g["source"], g["groups_logged"], f"{g['rollout_acc']:.1f}", f"{g['label_acc_all']:.1f}",
          g["contested"], f"{g['label_acc_contested']:.1f}", g["majority_gate"],
          f"{g['label_acc_majority_gate']:.1f}",
          ("%.1f" % g["reward_acc"]) if g["reward_acc"] != "" else ""] for g in groups],
    ))
    with open(os.path.join(out_dir, "summary.md"), "w") as handle:
        handle.write("\n".join(parts) + "\n")
    print(f"wrote {out_dir}/summary.md ({len(evals)} evals, {len(steps)} steps, {len(groups)} step-group rows, "
          f"{len(missing)} checkpoint evaluations missing)")


if __name__ == "__main__":
    main()
