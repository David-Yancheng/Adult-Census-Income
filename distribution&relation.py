import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).parent
csv_path = base / "traindata.csv"
lbl_path = base / "trainlable.txt"
out_dir = base / "distribution_relation_output"
out_dir.mkdir(exist_ok=True)

df = pd.read_csv(csv_path, na_values=["?"], low_memory=False)
labels = pd.read_csv(lbl_path, header=None).squeeze("columns").astype(int)
df = df.copy()
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
df[cat_cols] = df[cat_cols].replace("?", np.nan)
df[cat_cols] = df[cat_cols].fillna("unknown")

df["label"] = labels.values
num_cols = df.select_dtypes(include=[np.number]).columns.difference(["label"]).tolist()
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

sns.set(style="whitegrid")

for col in num_cols:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df[col], bins=30, kde=False, ax=axes[0], color="#4C78A8")
    axes[0].set_title(f"{col} distribution")
    sns.histplot(data=df, x=col, bins=30, hue="label", element="step", stat="density", common_norm=False, ax=axes[1])
    axes[1].set_title(f"{col} by label")
    plt.tight_layout()
    fig.savefig(out_dir / f"{col}.png", dpi=150)
    plt.close(fig)

def reduce_categories(s, top_k=15):
    vc = s.value_counts()
    top = vc.head(top_k).index
    return np.where(s.isin(top), s, "Other")

for col in cat_cols:
    s = df[col].astype(str)
    s_red = pd.Series(reduce_categories(s, top_k=15), index=s.index)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    order = pd.Series(s_red).value_counts().index
    sns.countplot(x=s_red, order=order, ax=axes[0], color="#4C78A8")
    axes[0].set_title(f"{col} distribution (top 15 + Other)")
    axes[0].tick_params(axis="x", rotation=45)
    tmp = pd.DataFrame({col: s_red, "label": df["label"]})
    ct = tmp.groupby([col, "label"]).size().reset_index(name="count")
    pivot = ct.pivot(index=col, columns="label", values="count").fillna(0)
    pivot = pivot.loc[order]
    pivot.plot(kind="bar", ax=axes[1], color=["#4C78A8", "#F58518"])
    axes[1].set_title(f"{col} by label (counts)")
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    fig.savefig(out_dir / f"{col}.png", dpi=150)
    plt.close(fig)

print("Saved figures to:", str(out_dir))
