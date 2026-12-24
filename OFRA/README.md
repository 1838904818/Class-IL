# OFRA and ETG

**OFRA** (Oracle-Free Routed Adapters) is a class-incremental intrusion detector. An MLP encoder is
trained on the first task and frozen. Each attack family then gets its own rank-8 LoRA adapter and
binary head, frozen once learned. At test time a DP-Means router and the heads choose the family
without a task label. 50 raw rows per family are kept as replay negatives.

**ETG** (Explanation-Trust Gate) records, for each family, whether its explanation can still be
trusted as the model keeps learning. It does not change model weights and is a proof of concept.

The method and results are described in
[`docs/OFRA_ETG_technical_brief.pdf`](docs/OFRA_ETG_technical_brief.pdf).

## Check the reported numbers

```bash
python check_results.py
```

This recomputes the tables from `results/` and needs only NumPy and SciPy.

| Dataset | OFRA forgetting | Least-forgetting baseline | OFRA accuracy | Most accurate baseline |
|---|---|---|---|---|
| NSL-KDD | 1.9 | 12.4 (DP-Means Replay) | 44.9 | 61.0 (iCaRL) |
| UNSW-NB15 | 10.0 | 32.0 (NCM-Frozen) | 41.4 | 49.0 (iCaRL) |
| CIC-IDS-2017 | 1.9 | 5.7 (DP-Means Replay) | 76.8 | 87.4 (DP-Means Replay) |
| CIC-IDS-2018 | 9.0 | 11.8 (iCaRL), not significant, p = 0.10 | 70.4 | 78.2 (DP-Means Replay) |
| NF-ToN-IoT-v2 | 5.6 | 8.1 (NCM-Frozen) | 68.9 | 68.9 (Replay) |

Values are percentages, means over seeds 42, 0, 1, 2 and 3. Accuracy is the mean of the per-task
accuracies after the last task. Forgetting is the mean, over earlier tasks, of the best earlier
accuracy minus the final accuracy.

OFRA forgets less but is not the most accurate method: on four of the five datasets it gives up
8 to 16 points of accuracy. Its explanations do not change on the isolated adapter path, which
follows from freezing. For the full decision, 6 of 298 transitions (2.0%) show silent drift.

## Reproduction status

| Dataset | Rerun, December 2026 | Accuracy, original and rerun | Forgetting, original and rerun |
|---|---|---|---|
| UNSW-NB15 | within our 2-point rule | 41.4 and 42.3 | 10.0 and 10.6 |
| CIC-IDS-2017 | **accuracy outside the rule** | 76.8 and 73.2 | 1.9 and 2.3 |
| NSL-KDD, CIC-IDS-2018, NF-ToN-IoT-v2 | not rerun | | |

- On CIC-IDS-2017 most of the gap comes from one original seed (seed 1: 88.2%, rerun 72.6%).
- The reruns held out 10% of the benign training rows, so they are close to the original
  setting but not identical.
- The original result files do not record the code commit or package versions. The reruns used
  PyTorch 2.6.0. Exact agreement should not be expected.

## Known limitations

- ETG was run on a shared MLP with replay, not on OFRA. Its ledger uses seed 42; the stability
  check uses seeds 42, 1, 2, 3 and 4.
- On NF-ToN-IoT-v2 the OFRA accuracy and forgetting runs came from `run_forgetting_extra.py`, which uses an
  earlier Transformer encoder (width 64, 5 pretraining epochs). The other four datasets use the
  MLP encoder (width 128, 8 epochs), so the NF-ToN-IoT-v2 row is a different variant. Its drift
  runs use the MLP encoder.
- The data split is the same for every seed. The CIC and NF data are split at random without
  removing duplicates, so identical rows can occur in both training and test data.
- In the CIC-IDS-2017 files used here, 2,180 Web Attack rows have a damaged dash in the label.
  The loader does not recognise them and drops them, so WebAttack is empty and seven of the
  eight classes are present. A differently encoded copy of the dataset may keep these rows and
  give other numbers. The loader prints a warning with the count.
- Benign rows are capped at 200,000 for CIC-IDS-2017, and every class at 50,000 for
  CIC-IDS-2018 and NF-ToN-IoT-v2.

## Run the experiments

```bash
pip install -r requirements.txt
```

`requirements.txt` pins PyTorch 2.6.0, the version of the December reruns; the other original
versions are not known. On 24 December 2026 the commands below, except `run_forgetting_extra.py`,
were run on a small made-up dataset with Python 3.12 and PyTorch 2.16 to confirm that they start
and finish. That checks the code, not the reported numbers.
Put the datasets here:

| Folder | Files | Source |
|---|---|---|
| `datasets/nsl-kdd/` | `KDDTrain+.txt`, `KDDTest+.txt` | https://www.unb.ca/cic/datasets/nsl.html |
| `datasets/unsw-nb15/` | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| `datasets/cic-ids-2017/` | the eight `*.pcap_ISCX.csv` files | https://www.unb.ca/cic/datasets/ids-2017.html |
| `datasets/cic-ids-2018/` | the ten processed traffic CSV files | https://registry.opendata.aws/cse-cic-ids2018/ |
| `datasets/nf-ton-iot-v2/` | `NF-ToN-IoT-v2-train.csv`, `NF-ToN-IoT-v2-test.csv` | https://huggingface.co/datasets/Nora9029/NF-ToN-IoT-v2 |

Run everything from this folder. The scripts write into `results/`, so commit or copy the stored
files first, and use `git diff results/` to compare afterwards.

| Result | Command | Files |
|---|---|---|
| OFRA accuracy and forgetting | `python -m src_v2.multi_seed_ofra --datasets UNSW-NB15 --out-suffix rerun` | `ofra_v05_*.json` |
| Baselines | `python -m src.main --datasets UNSW-NB15 --seeds 42 0 1 2 3 --out-suffix _5seed --skip-figures` | `*_results_5seed.json` |
| NCM-Frozen, and all NF-ToN-IoT-v2 runs | `python -m src_v3.build_cache --datasets UNSW-NB15`, then `python run_forgetting_extra.py` | `forgetting_extra_*.json` |
| Drift of OFRA's isolated path and the baselines | `python -m src_v3.shap_stability --dataset UNSW-NB15 --seed 42` | `shap_stability_*.json` |
| Drift of OFRA's full decision | `python -m src_v3.decision_stability --dataset UNSW-NB15 --seed 42` | `decision_stability_*.json` |
| ETG ledger | `python exp_etg.py UNSW-NB15` | `etg_*.json` |
| ETG engine comparison | `python exp_etg_ablation.py UNSW-NB15` | `etgabl_*.json` |
| ETG over five seeds | `python exp_etg_multiseed.py UNSW-NB15` | `etgms_*.json` |
| Repair attempt and its per-family audit | `python exp_etg_repair.py UNSW-NB15`, `python exp_etg_repair_audit.py UNSW-NB15` | `etgrep_*.json`, `etgrepaudit_*.json` |

`run_forgetting_extra.py` covers all five datasets and skips every run whose result file already exists,
so move the stored `forgetting_extra_*.json` files away before a rerun. The drift scripts also read the cache made by `build_cache`; build it once per dataset. NSL-KDD and
UNSW-NB15 are the smallest datasets and the best place to start.

OFRA was called PILoRA in earlier versions. The name was changed in the code and in the text
fields of the stored results; no number was changed.

## Use of AI tools

Claude (Anthropic) and Codex (OpenAI) were used to help implement and run the code and to edit
the documentation.
