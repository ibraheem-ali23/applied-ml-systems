# Task 03 — Time-Aware Ransomware Address Classification

Binary classification of Bitcoin addresses as ransomware-related or not, using the
UCI **BitcoinHeist** transaction-graph dataset. The project is built around realistic
deployment conditions: strict chronological train / validation / test splits, an
address-overlap audit, train-only preprocessing, imbalance-appropriate metrics
(PR-AUC first, never accuracy) and a concept-drift audit on unseen ransomware families.

> Status: in progress. Results sections are generated automatically by
> `src/build_report.py` from the files in `reports/metrics/`.

## Dataset

- Source: [UCI BitcoinHeist Ransomware Address Dataset](https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset)
  (also mirrored on Kaggle under the name "BitcoinHeist").
- File: `BitcoinHeistData.csv` (~2.9M rows, ~225 MB).
- Columns: `address`, `year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`, `label`.
- Target: `is_ransomware = (label != "white")`. The original family `label` is kept only for
  post-hoc error analysis and is never used as a feature.

### Getting the data

Option A — automatic download (~110 MB zip) from the repo root:

```
python task-03-ransomware-detection\src\data_loader.py --download
```

Option B — manual: download the zip from the UCI page (or a Kaggle mirror), extract it and
place the CSV at:

```
task-03-ransomware-detection\data\raw\BitcoinHeistData.csv
```

Raw and processed data are git-ignored and never committed.

## Project structure

```
task-03-ransomware-detection/
├── data/raw/            # BitcoinHeistData.csv (git-ignored)
├── data/processed/      # cleaned data and chronological splits (git-ignored)
├── models/              # trained models (git-ignored, reproducible)
├── reports/metrics/     # JSON / CSV metric and audit artifacts (committed)
├── reports/figures/     # PNG diagnostic plots (committed)
└── src/                 # pipeline scripts
```

## Setup

```
pip install -r task-03-ransomware-detection\requirements.txt
```
