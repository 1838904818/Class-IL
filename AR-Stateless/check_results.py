"""Recompute the main results table from the stored confusion matrices.

    python check_results.py

Reads ``results/`` only: no dataset and no training. Values are percentages at the 1%
false-positive-rate target, means over seeds 10-14, with the range of the measured test
false-positive rate after the last task.
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
SEEDS = range(10, 15)
TARGET = "0.01"
DATASETS = {"UNSW-NB15": "unsw-nb15", "CIC-IDS-2017": "cic-ids-2017", "CSE-CIC-IDS2018": "cse-cic-ids2018"}
METHODS = {
    "AR-Stateless": "confirmation/{d}/R3-A_seed{s}",
    "R3-L": "confirmation/{d}/R3-L_seed{s}",
    "R3-H": "benign_volume_and_hybrid/{d}/R3-H/seed{s}",
    "ER-Bal-TabT": "er_bal_tabt/{d}/seed{s}",
}


def scores(matrices, tasks):
    """Final BAcc, incremental BAcc, forgetting and final benign FPR of one run."""
    recalls, seen = [], []
    for matrix, new in zip(matrices, tasks):
        matrix = np.asarray(matrix)
        seen += new
        recalls.append({c: matrix[c, c] / matrix[c].sum() for c in seen})
    old = [c for task in tasks[:-1] for c in task]
    forgetting = np.mean([max(r[c] for r in recalls[:-1] if c in r) - recalls[-1][c] for c in old])
    last = np.asarray(matrices[-1])
    return (np.mean(list(recalls[-1].values())), np.mean([np.mean(list(r.values())) for r in recalls]),
            forgetting, 1 - last[0, 0] / last[0].sum())


def main():
    print(f"{'dataset':17s}{'method':14s}{'final BAcc':>11s}{'incr. BAcc':>11s}{'forgetting':>11s}   final test FPR")
    for name, folder in DATASETS.items():
        for method, pattern in METHODS.items():
            rows = []
            for seed in SEEDS:
                run = json.loads((R / pattern.format(d=folder, s=seed) / "result.json").read_text(encoding="utf-8"))
                tasks = run.get("tasks") or run["identity"]["tasks"]
                rows.append(scores([c["operating_points"][TARGET]["confusion_matrix"]
                                    for c in run["checkpoints"]], tasks))
            rows = 100 * np.array(rows)
            final, incremental, forgetting, _ = rows.mean(0)
            print(f"{name:17s}{method:14s}{final:11.2f}{incremental:11.2f}{forgetting:11.2f}"
                  f"   {rows[:, 3].min():.2f}-{rows[:, 3].max():.2f}")


if __name__ == "__main__":
    main()
