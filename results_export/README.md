# Exported results

Everything needed to analyse the runs without access to the cluster.

| File | Contents |
|---|---|
| `summary.md` | One table per run: GSM8K / MATH-500 accuracy per checkpoint, training statistics per step. Written by `csd3/export_results.py`. |
| `evals.csv` | One row per evaluation (run, checkpoint, task, settings, correct, total, accuracy). |
| `train_steps.csv` | One row per training step (reward, vote statistics, sampling attempts, timing). |
| `groups.csv` | One row per training step and rollout group. |
| `raw_results_part1.tar.xz` | Raw files as of 2026-12-07 00:50 GMT; the file list is in `raw_results_part1.files.txt`. |
| `raw_results_part2_arc64.tar.xz` | Added 2026-12-07 01:45 GMT, same layout: the base model's 8-rollout vote probe on ARC-Challenge at generation length 64 (`probe_results/.../arc-test_len64_block1_t0.6_n8_q1172`) and the ARC zero-shot CoT evaluation of the uniform-vote step-35 checkpoint at length 64. |
| `raw_results_part3_e0w_final.tar.xz` | Added 2026-12-07 06:25 GMT: the complete training log and group statistics of the weighted-vote run (35 steps). It replaces the copy of that log in part 1, which stops at step 33. The step-35 checkpoint exists on the cluster; whether it was evaluated before the shutdown is stated in the report. |
| `raw_results_part4_e0w_step35_evals.tar.xz` | Added 2026-12-07 06:52 GMT: evaluations of the weighted-vote step-35 checkpoint (GSM8K per-question records; MATH-500 and HumanEval with the upstream code) and their logs. |

`raw_results_part1.tar.xz` unpacks to:

- `eval_results/<run>/<checkpoint>.<task>.<length>.<block>.t<temperature>/` — `evaluation_log.json` and
  `per_question.rank*.jsonl` (question, model output, extracted answer, correct) for every GSM8K and
  MATH-500 evaluation; `humaneval_samples_merged.jsonl` and `mbpp_samples_merged.jsonl` for the code
  tasks; the lm-eval `results_*.json` and `samples_*.jsonl` for ARC-Challenge zero-shot CoT; and the
  evaluation logs next to them.
- `probe_results/` — the base model's 8-rollout vote probes (`probe_details.jsonl` has the eight answers,
  confidences and the majority per question).
- `<run>/group_stats.rank*.jsonl` — per-group training statistics.
- `<run>.log` — full training logs.

Paired comparisons can be recomputed from the unpacked tree with
`DTTRL_RUNS=<unpacked directory> python3 csd3/paired_compare.py ...`.

Model checkpoints are not here (30 GB each); they stay on the cluster's project storage.
