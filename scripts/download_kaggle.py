"""Download a timestamped Reddit dataset into data/raw using kagglehub."""
from pathlib import Path
import shutil

import kagglehub
import pandas as pd


DATASET = "assil22/reddit-news-dataset"
DATE_COLUMNS = {"created_utc", "created_at", "timestamp", "date", "datetime"}
destination = Path("data/raw")
destination.mkdir(parents=True, exist_ok=True)
source = Path(kagglehub.dataset_download(DATASET))
copied = 0
for file in source.glob("*.csv"):
    columns = {str(column).lower().strip() for column in pd.read_csv(file, nrows=0).columns}
    if not columns.intersection(DATE_COLUMNS):
        print(f"Skipping {file.name}: no timestamp column")
        continue
    target = destination / file.name
    shutil.copy2(file, target)
    copied += 1
    print(f"Ready: {target}")

if not copied:
    raise RuntimeError(f"Dataset {DATASET} contained no timestamped CSV files")
