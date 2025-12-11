import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
import xgboost as xgb
import matplotlib.pyplot as plt


def main():
    data_path = Path(r"c:\Users\yanch\Desktop\人工智能\project2\traindata_clean.csv")
    label_path = Path(r"c:\Users\yanch\Desktop\人工智能\project2\trainlable.txt")

    df = pd.read_csv(data_path)
    labels = pd.read_csv(label_path, header=None, names=["label"])  # 0/1

    if len(labels) != len(df):
        raise ValueError(f"标签行数({len(labels)})与特征行数({len(df)})不一致")

    df["label"] = labels["label"].astype(int)

    feature_cols_num = [
        "age",
        "fnlwgt",
        "education.num",
        "capital.gain",
        "capital.loss",
        "hours.per.week",
    ]
    feature_cols_cat = [
        "workclass",
        "education",
        "marital.status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native.country",
    ]

    X = df[feature_cols_cat + feature_cols_num].copy()
    y = df["label"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # One-hot encode categoricals
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X_train_cat = ohe.fit_transform(X_train[feature_cols_cat])
    X_val_cat = ohe.transform(X_val[feature_cols_cat])

    # Combine with numeric features (as dense arrays)
    X_train_num = X_train[feature_cols_num].to_numpy()
    X_val_num = X_val[feature_cols_num].to_numpy()

    # Stack sparse + dense by converting dense to sparse and hstack
    from scipy import sparse

    X_train_final = sparse.hstack([X_train_cat, sparse.csr_matrix(X_train_num)])
    X_val_final = sparse.hstack([X_val_cat, sparse.csr_matrix(X_val_num)])

    # Class imbalance handling
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / max(pos, 1)

    # DMatrix + early stopping via xgboost.train
    dtrain = xgb.DMatrix(X_train_final, label=y_train)
    dval = xgb.DMatrix(X_val_final, label=y_val)

    params = {
        "objective": "binary:logistic",
        "eval_metric": ["logloss", "auc", "aucpr"],
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "tree_method": "hist",
        "scale_pos_weight": float(scale_pos_weight),
    }

    evals_result = {}
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=2000,
        evals=[(dtrain, "train"), (dval, "validation")],
        early_stopping_rounds=50,
        evals_result=evals_result,
        verbose_eval=False,
    )

    # Save metric curves
    out_dir = Path.cwd() / "xgb_output"
    out_dir.mkdir(exist_ok=True)

    def plot_metric(metric: str):
        if metric not in evals_result.get("train", {}):
            return
        t = evals_result["train"][metric]
        v = evals_result["validation"][metric]
        plt.figure(figsize=(6, 4))
        plt.plot(t, label="train")
        plt.plot(v, label="validation")
        plt.xlabel("Iteration")
        plt.ylabel(metric)
        plt.title(f"{metric} curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"metric_{metric}.png", dpi=150)
        plt.close()

    for m in ("logloss", "auc", "aucpr"):
        plot_metric(m)

    # Best iteration info
    try:
        best_iter = booster.best_iteration
    except AttributeError:
        best_iter = getattr(booster, "best_ntree_limit", None)
        if isinstance(best_iter, int):
            best_iter = best_iter - 1
    with open(out_dir / "best_iteration.txt", "w", encoding="utf-8") as f:
        f.write(str(best_iter))

    # If a best_iteration file from ablation exists, use it to align prediction
    best_iter_file = out_dir / "best_iteration.txt"
    if best_iter_file.exists():
        try:
            chosen = int(best_iter_file.read_text(encoding="utf-8").strip())
            if chosen >= 0:
                best_iter = chosen
        except Exception:
            pass

    # Predictions and metrics (use best iteration if available)
    if isinstance(best_iter, int):
        proba = booster.predict(dval, iteration_range=(0, best_iter + 1))
    else:
        proba = booster.predict(dval)

    roc_auc = roc_auc_score(y_val, proba)
    pr_auc = average_precision_score(y_val, proba)

    # Choose threshold maximizing F1 on validation
    precision, recall, thresholds = precision_recall_curve(y_val, proba)
    thresholds = np.r_[thresholds, 1.0]  # align lengths
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = np.nanargmax(f1_scores)
    best_threshold = thresholds[best_idx]
    pred_best = (proba >= best_threshold).astype(int)
    f1_best = f1_score(y_val, pred_best)
    precision_best = precision_score(y_val, pred_best)
    recall_best = recall_score(y_val, pred_best)
    cm_best = confusion_matrix(y_val, pred_best)

    print("=== 验证集评测（考虑类别不平衡） ===")
    print(f"样本数: {len(y_val)}, 正类比例: {y_val.mean():.2%}")
    print(f"Best iteration: {best_iter}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC (Average Precision): {pr_auc:.4f}")
    print("--- 最优F1阈值 ---")
    print(f"Best Threshold: {best_threshold:.3f}")
    print(f"F1: {f1_best:.4f}, Precision: {precision_best:.4f}, Recall: {recall_best:.4f}")
    print(f"Confusion Matrix:\n{cm_best}")
    print(f"指标曲线已保存至: {out_dir}")


if __name__ == "__main__":
    main()

