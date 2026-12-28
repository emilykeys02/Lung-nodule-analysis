# -*- coding: utf-8 -*-
"""
04_spliy.py

loads patches.csv with pandas
Splits the data into 70/15/15 for train validation and test sets, grouped by pid
save the three CSVs seperately

with open("patches.csv", mode="r", newline="", encoding="utf-8") as file:
    reader= csv.reader(file)
    header = next(reader)

"""
  
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1])) 

from src.config import PATCH_DIR

df = pd.read_csv(PATCH_DIR / "patches.csv")


sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
train_val_idx, test_idx = next(sgkf_test.split(df, df["label"],df["pid"]))

train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop = True)

sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
train_idx, val_idx = next(sgkf_val.split(train_val_df, train_val_df["label"], train_val_df["pid"]))

train_df = train_val_df.iloc[train_idx].reset_index(drop = True)
val_df = train_val_df.iloc[val_idx].reset_index(drop=True)


# Ensure no group overlaps and check shapes
assert set(train_df["pid"]).isdisjoint(set(val_df["pid"]))
assert set(train_df["pid"]).isdisjoint(set(test_df["pid"]))
assert set(val_df["pid"]).isdisjoint(set(test_df["pid"]))

print(f"Train shape: {train_df.shape} | Val shape: {val_df.shape} | Test shape: {test_df.shape}")
print(train_df["label"].value_counts())
print(train_df["pid"].nunique())

train_df.to_csv(PATCH_DIR / "train.csv", index=False)
val_df.to_csv(PATCH_DIR / "val.csv", index=False)
test_df.to_csv(PATCH_DIR / "test.csv", index=False)

