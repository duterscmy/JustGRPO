#!/usr/bin/env python3
"""Summarise a rollout probe (eval_gsm8k_probe.py output) as Markdown.

Reads every ``probe_details*.jsonl`` in a probe output directory (the merged
file if present, otherwise the per-rank files, so it also works on a probe
that is still running) and reports the quantities that matter for
majority-vote pseudo-label RL:

* single-rollout accuracy, Maj@N, confidence-weighted vote, Pass@N;
* the share of unanimous groups (these give zero advantage and are the ones
  dynamic sampling rejects);
* pseudo-label accuracy on the *contested* groups, i.e. the groups that
  actually produce a gradient;
* pseudo-label accuracy as a function of the majority share (does agreement
  work as a label-free gate?);
* the same numbers per MATH difficulty level when metadata is available.

Standard library only; runs on a login node.

Usage: python3 csd3/analyze_probe.py <probe_output_dir> [more dirs ...]
"""

import glob
import json
import os
import sys
from collections import defaultdict


def load_rows(directory):
    merged = os.path.join(directory, "probe_details.jsonl")
    paths = [merged] if os.path.isfile(merged) else sorted(
        glob.glob(os.path.join(directory, "probe_details.rank*.jsonl"))
    )
    rows = {}
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially written last line of a running probe
                rows[row["dataset_index"]] = row
    return list(rows.values())


def pct(numerator, denominator):
    return "n/a" if denominator == 0 else f"{100.0 * numerator / denominator:.1f}"


def summarise(rows):
    n = len(rows)
    metrics = [row["metrics"] for row in rows]
    group = metrics[0]["num_rollouts"] if metrics else 0
    contested = [m for m in metrics if not m["all_same"]]
    unanimous = [m for m in metrics if m["all_same"]]
    return {
        "n": n,
        "group": group,
        "rollout_acc": sum(m["rollout_accuracy"] for m in metrics),
        "maj": sum(m["majority_expected_tie_accuracy"] for m in metrics),
        "wmaj": sum(m["weighted_majority_expected_tie_accuracy"] for m in metrics),
        "pass": sum(1 for m in metrics if m["num_correct_rollouts"] > 0),
        "n_unanimous": len(unanimous),
        "unanimous_correct": sum(m["majority_is_correct"] for m in unanimous),
        "n_contested": len(contested),
        "contested_maj": sum(m["majority_expected_tie_accuracy"] for m in contested),
        "contested_pass": sum(1 for m in contested if m["num_correct_rollouts"] > 0),
    }


def table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines]
    return "\n".join(out)


def summary_line(label, s):
    n = s["n"]
    return [
        label,
        n,
        pct(s["rollout_acc"], n),
        pct(s["maj"], n),
        pct(s["wmaj"], n),
        pct(s["pass"], n),
        pct(s["n_unanimous"], n),
        pct(s["unanimous_correct"], s["n_unanimous"]),
        pct(s["contested_maj"], s["n_contested"]),
        pct(s["contested_pass"], s["n_contested"]),
    ]


def report(directory):
    rows = load_rows(directory)
    if not rows:
        print(f"## {directory}\n\n(no records yet)\n")
        return
    overall = summarise(rows)
    group = overall["group"]
    print(f"## {os.path.basename(os.path.normpath(directory))}\n")
    print(f"{overall['n']} questions, {group} rollouts per question.\n")

    header = [
        "subset", "n", "rollout acc", f"Maj@{group}", f"conf-weighted@{group}",
        f"Pass@{group}", "unanimous %", "unanimous correct %",
        "contested: majority correct %", f"contested: Pass@{group}",
    ]
    lines = [summary_line("all", overall)]
    by_level = defaultdict(list)
    for row in rows:
        level = (row.get("meta") or {}).get("level")
        if level is not None:
            by_level[int(level)].append(row)
    for level in sorted(by_level):
        lines.append(summary_line(f"level {level}", summarise(by_level[level])))
    print(table(header, lines))

    print("\nPseudo-label accuracy by majority share "
          "(share = votes for the top answer / rollouts):\n")
    buckets = defaultdict(list)
    for row in rows:
        m = row["metrics"]
        buckets[round(m["majority_ratio"] * group)].append(m)
    lines = []
    cumulative_n = cumulative_correct = 0.0
    for votes in sorted(buckets, reverse=True):
        ms = buckets[votes]
        correct = sum(m["majority_expected_tie_accuracy"] for m in ms)
        cumulative_n += len(ms)
        cumulative_correct += correct
        lines.append([
            f"{votes}/{group}", len(ms), pct(len(ms), overall["n"]),
            pct(correct, len(ms)),
            pct(cumulative_n, overall["n"]),
            pct(cumulative_correct, cumulative_n),
        ])
    print(table(
        ["top-answer votes", "questions", "% of all", "majority correct %",
         "coverage if gated at >= this", "label accuracy if gated at >= this"],
        lines,
    ))

    # Rollout-level: does pre-EOS commit confidence separate right from wrong?
    right = [r["pre_eos_mean_commit_confidence"] for row in rows
             for r in row["rollouts"] if r["is_correct"]]
    wrong = [r["pre_eos_mean_commit_confidence"] for row in rows
             for r in row["rollouts"] if not r["is_correct"]]
    if right and wrong:
        wins = ties = 0
        # AUROC by rank statistic on a subsample-free exact count would be
        # O(n*m); sort-based computation keeps it cheap.
        merged = sorted([(v, 1) for v in right] + [(v, 0) for v in wrong])
        rank_sum = 0.0
        i = 0
        while i < len(merged):
            j = i
            while j < len(merged) and merged[j][0] == merged[i][0]:
                j += 1
            average_rank = (i + j + 1) / 2.0
            rank_sum += average_rank * sum(label for _, label in merged[i:j])
            i = j
        auroc = (rank_sum - len(right) * (len(right) + 1) / 2.0) / (len(right) * len(wrong))
        print(
            f"\nRollout confidence (pre-EOS mean commit probability): "
            f"correct {sum(right) / len(right):.4f} vs incorrect {sum(wrong) / len(wrong):.4f}; "
            f"AUROC for correctness {auroc:.3f} "
            f"({len(right)} correct / {len(wrong)} incorrect rollouts).\n"
        )
    else:
        print()


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for directory in sys.argv[1:]:
        report(directory)


if __name__ == "__main__":
    main()
