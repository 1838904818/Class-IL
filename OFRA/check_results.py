"""Recompute the reported OFRA and ETG tables from the stored result files.

    python check_results.py

Needs only NumPy and SciPy, reads ``results/`` and trains nothing. The last block
compares the December 2026 reruns with the original runs.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parent / "results"
SEEDS = [42, 0, 1, 2, 3]
DATASETS = ["NSL-KDD", "UNSW-NB15", "CIC-IDS-2017", "CIC-IDS-2018", "NF-ToN-IoT-v2"]


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def slug(name):
    return name.lower().replace("-", "_")


def forgetting_and_accuracy():
    """{dataset: {method: (forgetting per seed, accuracy per seed)}}, seeds in SEEDS order."""
    ttest = load("ofra_ttest_v2.json")
    out = {ds: {} for ds in DATASETS}
    for f, a in zip(ttest["forgetting"], ttest["accuracy"]):
        assert f["dataset"] == a["dataset"]
        out[f["dataset"]]["OFRA"] = (f["ofra_per_seed"], a["ofra_per_seed"])
    for ds in DATASETS:
        phase1 = R / f"{ds}_results_5seed.json"
        if phase1.exists():
            stored = json.loads(phase1.read_text(encoding="utf-8"))
            assert stored["seeds"] == SEEDS
            for method, v in stored["results"].items():
                if not method.startswith("Joint"):
                    out[ds][method] = (v["per_seed"]["avg_forgetting"], v["per_seed"]["avg_accuracy"])
        extra = defaultdict(dict)
        for path in R.glob(f"forgetting_extra_{slug(ds)}_*_seed*.json"):
            v = json.loads(path.read_text(encoding="utf-8"))
            extra[v["method"]][v["seed"]] = (v["avg_forgetting"], v["avg_accuracy"])
        for method, v in extra.items():
            out[ds][method] = tuple([v[s][i] for s in SEEDS] for i in (0, 1))
    return out


def table_forgetting(data):
    print("Forgetting and accuracy (means over five seeds, %)")
    for ds in DATASETS:
        f0, a0 = map(np.asarray, data[ds]["OFRA"])
        print(f"\n  {ds}: OFRA forgetting {100 * f0.mean():.2f}, accuracy {100 * a0.mean():.2f}")
        rows = sorted((np.mean(f), m, f, a) for m, (f, a) in data[ds].items() if m != "OFRA")
        for _, m, f, a in rows:
            p = stats.ttest_rel(f, f0).pvalue
            print(f"    {m:22s} forgetting {100 * np.mean(f):6.2f} ({np.mean(f) / f0.mean():5.2f}x OFRA, "
                  f"paired p = {p:.2g})  accuracy {100 * np.mean(a):6.2f} "
                  f"(OFRA {100 * (a0.mean() - np.mean(a)):+.1f} pp)")


def drift(transitions):
    changed = kept = 0
    for step in transitions:
        for m in step["per_class"].values():
            if m.get("acc_change") is None or m["acc_change"] <= -0.05:
                continue
            kept += 1
            changed += m["top15_jaccard"] < 0.70
    return np.array([changed, kept])


def table_drift():
    print("\nSilent drift: accuracy kept (change > -5 pp) but top-15 Jaccard < 0.70")
    pooled = np.zeros(2, int)
    for ds in DATASETS:
        total = defaultdict(lambda: np.zeros(2, int))
        for s in SEEDS:
            for method, v in load(f"shap_stability_{slug(ds)}_seed{s}.json")["methods"].items():
                name = "OFRA, isolated adapter" if method == "OFRA" else method
                total[name] += drift(v["transitions"])
            total["OFRA, full decision"] += drift(
                load(f"decision_stability_{slug(ds)}_seed{s}.json")["decision_level_transitions"])
        pooled += total["OFRA, full decision"]
        print(f"  {ds:14s} " + "; ".join(f"{m} {a}/{b} = {100 * a / b:.1f}%" for m, (a, b) in total.items()))
    print(f"  OFRA, full decision, pooled: {pooled[0]}/{pooled[1]} = {100 * pooled[0] / pooled[1]:.1f}%")


def table_etg():
    print("\nETG on a shared MLP with replay (seed 42)")
    for ds in DATASETS:
        a = load(f"etgabl_{slug(ds)}.json")
        ms = load(f"etgms_{slug(ds)}.json")
        print(f"  {ds:14s} occlusion certifies {a['occ_admits']}/{a['n']}, input-gradient {a['ig_admits']}/{a['n']}, "
              f"decisions that differ {a['flips']}; five-seed record: "
              + ", ".join(f"{k}={v}" for k, v in ms.items() if isinstance(v, (int, float, list)) and k != "seeds"
                          and len(str(v)) < 60))


def reruns():
    print("\nReruns of December 2026 against the original runs (accuracy and forgetting, %)")
    for path in sorted((R / "rerun_2026-12").glob("*.json")):
        v = json.loads(path.read_text(encoding="utf-8"))
        for metric in ("accuracy", "forgetting"):
            new, old = np.asarray(v[metric]["rerun"]), np.asarray(v[metric]["original"])
            d = new.mean() - old.mean()
            p = stats.ttest_rel(new, old).pvalue
            ok = abs(d) <= 0.02 and p >= 0.05
            print(f"  {v['dataset']:14s} {metric:10s} original {100 * old.mean():.2f}, rerun {100 * new.mean():.2f}, "
                  f"difference {100 * d:+.2f} pp, paired p = {p:.2f}: {'within' if ok else 'OUTSIDE'} the 2 pp rule")


if __name__ == "__main__":
    table_forgetting(forgetting_and_accuracy())
    table_drift()
    table_etg()
    reruns()
