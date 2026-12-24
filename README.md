# Class-incremental network intrusion detection

Two separate projects on class-incremental intrusion detection. Each folder has its own
code, stored results, technical document and instructions.

| Folder | Method | Document |
|---|---|---|
| [`AR-Stateless/`](AR-Stateless) | Fresh benign data at every task, a fixed memory for old attacks, and a tree ensemble retrained from scratch | [technical report](AR-Stateless/docs/AR_Stateless_technical_report.pdf), [15-page summary](AR-Stateless/docs/AR_Stateless_summary.pdf) |
| [`OFRA/`](OFRA) | OFRA: a frozen encoder with one LoRA adapter per attack family, selected without a task label. ETG: a check on whether each family's explanation can still be trusted | [technical brief](OFRA/docs/OFRA_ETG_technical_brief.pdf) |

The two projects use different data preparation, splits, metrics and calibration, so their
numbers must not be compared with each other.

## Quick check without any dataset

Both commands recompute reported numbers from the stored result files. They need Python 3.9 or later,
NumPy and SciPy.

```bash
cd AR-Stateless && python check_results.py
```

```bash
cd OFRA && python check_results.py
```

## Full runs

Datasets are not included. Each folder's README gives the download pages, the file layout and
the training commands. Use a separate Python environment for each folder.

## What can and cannot be reproduced

- **AR-Stateless**: the code trains AR-Stateless and its control R3-L. On the machine that
  produced the results it returned the same confusion matrices for seeds 10–14 on four datasets.
  The other comparison methods are included as run records, not as code.
- **OFRA**: UNSW-NB15 was rerun in December 2026 and agreed with the original within 2 points.
  CIC-IDS-2017 agreed on forgetting but not on accuracy (73.2% against 76.8%). The other three
  datasets were not rerun. Details are in [`OFRA/README.md`](OFRA/README.md).

## License

MIT. The datasets keep their own terms.
