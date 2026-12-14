# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: notebooks//ipynb,stages//py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
# ---

# %% [markdown]
# # Stage 0: Download Tox21
# Get the dataset from Kaggle, keep an untouched copy in `data/raw`, and take a first look.

# %%
import shutil
import sys
from pathlib import Path

import kagglehub
import pandas as pd

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config


# %%
def find_csv(folder):
    """Return the only CSV file inside the downloaded folder."""
    csv_files = list(Path(folder).rglob("*.csv"))
    if len(csv_files) != 1:
        raise ValueError(f"Expected 1 CSV file, found: {csv_files}")
    return csv_files[0]


def download_raw():
    """Download the dataset once. An existing raw file is never overwritten."""
    if config.RAW_CSV.exists():
        print("Raw file already exists, skipping download.")
        return
    path = kagglehub.dataset_download("epicskills/tox21-dataset")
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    shutil.copy(find_csv(path), config.RAW_CSV)


# %%
download_raw()

# %%
df = pd.read_csv(config.RAW_CSV)

print("File:", config.RAW_CSV)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.head().to_string())

# %%
# Do the task names in config.py match the CSV?
missing = [task for task in config.TASKS if task not in df.columns]
extra = [col for col in df.columns if col not in config.TASKS]

print("Tasks not found in CSV:", missing)
print("Other columns in CSV:", extra)
