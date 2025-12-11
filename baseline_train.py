import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from scipy import sparse

def main():
    data_path = Path(r"c:\Users\yanch\Desktop\人工智能\project2\traindata_clean.csv")
    label_path = Path(r"c:\Users\yanch\Desktop\人工智能\project2\trainlable.txt")
    df = pd.read_csv(data_path)
    labels = pd.read_csv(label_path, header=None, names=["label"])  
    if len(labels) != len(df):
        raise ValueError("标签与特征行数不一致")
    df["label"] = labels["label"].astype(int)

    num_cols = ["age","fnlwgt","education.num","capital.gain","capital.loss","hours.per.week"]
    cat_cols = ["workclass","education","marital.status","occupation","relationship","race","sex","native.country"]

    X = df[cat_cols + num_cols]
    y = df["label"].values
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X_train_cat = ohe.fit_transform(X_train[cat_cols])
    X_val_cat = ohe.transform(X_val[cat_cols])
    X_train_num = X_train[num_cols].to_numpy()
    X_val_num = X_val[num_cols].to_numpy()
    X_train_final = sparse.hstack([X_train_cat, sparse.csr_matrix(X_train_num)])
    X_val_final = sparse.hstack([X_val_cat, sparse.csr_matrix(X_val_num)])

    print("=== 验证集评测（基线模型） ===")
    print(f"样本数: {len(y_val)}, 正类比例: {y_val.mean():.2%}")

    dummy = DummyClassifier(strategy="stratified", random_state=42)
    dummy.fit(X_train_final, y_train)
    proba_d = dummy.predict_proba(X_val_final)[:,1]
    roc_auc_d = roc_auc_score(y_val, proba_d)
    pr_auc_d = average_precision_score(y_val, proba_d)
    pred_d = (proba_d >= 0.5).astype(int)
    f1_d = f1_score(y_val, pred_d)
    p_d = precision_score(y_val, pred_d)
    r_d = recall_score(y_val, pred_d)
    cm_d = confusion_matrix(y_val, pred_d)
    print("--- DummyClassifier ---")
    print(f"ROC-AUC: {roc_auc_d:.4f}, PR-AUC: {pr_auc_d:.4f}")
    print(f"F1: {f1_d:.4f}, Precision: {p_d:.4f}, Recall: {r_d:.4f}")
    print(f"Confusion Matrix:\n{cm_d}")

    clf = LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000)
    clf.fit(X_train_final, y_train)
    proba = clf.predict_proba(X_val_final)[:,1]
    roc_auc = roc_auc_score(y_val, proba)
    pr_auc = average_precision_score(y_val, proba)
    pred_def = (proba >= 0.5).astype(int)
    f1_def = f1_score(y_val, pred_def)
    p_def = precision_score(y_val, pred_def)
    r_def = recall_score(y_val, pred_def)
    cm_def = confusion_matrix(y_val, pred_def)
    precision, recall, thresholds = precision_recall_curve(y_val, proba)
    thresholds = np.r_[thresholds, 1.0]
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = np.nanargmax(f1_scores)
    best_th = thresholds[best_idx]
    pred_best = (proba >= best_th).astype(int)
    f1_best = f1_score(y_val, pred_best)
    p_best = precision_score(y_val, pred_best)
    r_best = recall_score(y_val, pred_best)
    cm_best = confusion_matrix(y_val, pred_best)
    print("--- LogisticRegression (baseline) ---")
    print(f"ROC-AUC: {roc_auc:.4f}, PR-AUC: {pr_auc:.4f}")
    print("默认阈值 0.5")
    print(f"F1: {f1_def:.4f}, Precision: {p_def:.4f}, Recall: {r_def:.4f}")
    print(f"Confusion Matrix:\n{cm_def}")
    print("最优F1阈值")
    print(f"Best Threshold: {best_th:.3f}")
    print(f"F1: {f1_best:.4f}, Precision: {p_best:.4f}, Recall: {r_best:.4f}")
    print(f"Confusion Matrix:\n{cm_best}")

if __name__ == "__main__":
    main()

