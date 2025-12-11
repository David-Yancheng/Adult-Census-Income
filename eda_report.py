import pandas as pd
import numpy as np
from pathlib import Path

base = Path(__file__).parent
csv_path = base / "traindata.csv"
lbl_path = base / "trainlable.txt"

csv_lines = sum(1 for _ in open(csv_path, "r", encoding="utf-8"))
lbl_lines = sum(1 for _ in open(lbl_path, "r", encoding="utf-8"))
print("CSV lines:", csv_lines)
print("Label lines:", lbl_lines)
print("Rows match (accounting header):", lbl_lines == csv_lines - 1)

df = pd.read_csv(csv_path, na_values=["?"], low_memory=False)
labels = pd.read_csv(lbl_path, header=None).squeeze("columns").astype(int)
print("Data shape:", df.shape)
print("Label shape:", labels.shape)

print("Columns:", list(df.columns))
print("Dtypes:\n", df.dtypes.to_string())

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

df[cat_cols] = df[cat_cols].replace("?", np.nan)
df[cat_cols] = df[cat_cols].fillna("unknown")

# missing = df.isna().sum().sort_values(ascending=False)
# print("Missing per column (after fill):\n", missing.to_string())

print("Numeric columns:", num_cols)
print("Categorical columns:", cat_cols)

if num_cols:
    desc = df[num_cols].describe().transpose()
    print("Numeric describe:\n", desc.to_string())

print("Label distribution:")
print(labels.value_counts().sort_index())

if num_cols:
    corr = df[num_cols].apply(pd.to_numeric, errors="coerce").corrwith(labels)
    print("Correlation with label (numeric):\n", corr.sort_values(ascending=False).to_string())

def top_freq(series, n=5):
    vc = series.value_counts(dropna=False).head(n)
    return vc

for c in cat_cols:
    vc = top_freq(df[c])
    print(f"Top values for {c}:")
    print(vc.to_string())

out_path = base / "traindata_clean.csv"
df.to_csv(out_path, index=False)
print("Cleaned CSV saved:", str(out_path))

