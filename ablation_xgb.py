import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score
from scipy import sparse
import matplotlib.pyplot as plt

def kfold_target_encode(X_train, y_train, X_val, cols, n_splits=5):
    global_mean = y_train.mean()
    enc_train = pd.DataFrame(index=X_train.index)
    enc_val = pd.DataFrame(index=X_val.index)
    for col in cols:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        tr_col = pd.Series(index=X_train.index, dtype=float)
        for tr_idx, te_idx in kf.split(X_train):
            tr_y = y_train[tr_idx]
            tr_x = X_train.iloc[tr_idx][col]
            te_x = X_train.iloc[te_idx][col]
            means = tr_x.to_frame().join(pd.Series(tr_y, index=tr_x.index, name="y")).groupby(col)["y"].mean()
            tr_col.iloc[te_idx] = te_x.map(means).fillna(global_mean)
        full_means = X_train[col].to_frame().join(pd.Series(y_train, index=X_train.index, name="y")).groupby(col)["y"].mean()
        enc_val[col] = X_val[col].map(full_means).fillna(global_mean)
        enc_train[col] = tr_col.values
    return enc_train, enc_val

def build_features(X_train, X_val, num_cols, cat_cols, encoding):
    if encoding == "onehot":
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        X_train_cat = ohe.fit_transform(X_train[cat_cols])
        X_val_cat = ohe.transform(X_val[cat_cols])
        X_train_num = sparse.csr_matrix(X_train[num_cols].to_numpy())
        X_val_num = sparse.csr_matrix(X_val[num_cols].to_numpy())
        Xtr = sparse.hstack([X_train_cat, X_train_num])
        Xva = sparse.hstack([X_val_cat, X_val_num])
        return Xtr, Xva
    else:
        tr_enc, va_enc = kfold_target_encode(X_train, y_train, X_val, cat_cols)
        Xtr = sparse.csr_matrix(np.hstack([tr_enc.values, X_train[num_cols].to_numpy()]))
        Xva = sparse.csr_matrix(np.hstack([va_enc.values, X_val[num_cols].to_numpy()]))
        return Xtr, Xva

def train_curve(Xtr, Xva, ytr, yva, early_stopping, max_rounds=600):
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva, label=yva)
    params = {
        "objective": "binary:logistic",
        "eval_metric": ["logloss", "auc", "aucpr"],
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "tree_method": "hist",
        "scale_pos_weight": float(((ytr == 0).sum()) / max((ytr == 1).sum(), 1)),
    }
    evals_result = {}
    booster = xgb.train(
        params=params,
        dtrain=dtr,
        num_boost_round=max_rounds,
        evals=[(dtr, "train"), (dva, "validation")],
        early_stopping_rounds=50 if early_stopping else None,
        evals_result=evals_result,
        verbose_eval=False,
    )
    if hasattr(booster, "best_iteration") and isinstance(booster.best_iteration, int):
        end_iter = booster.best_iteration + 1 if early_stopping else max_rounds
    else:
        end_iter = max_rounds
    f1_05 = []
    f1_best = []
    for i in range(1, end_iter + 1):
        proba = booster.predict(dva, iteration_range=(0, i))
        pred_05 = (proba >= 0.5).astype(int)
        f1_05.append(f1_score(yva, pred_05))
        prec, rec, thr = precision_recall(yva, proba)
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        idx = int(np.nanargmax(f1s))
        best_f1 = f1s[idx]
        f1_best.append(best_f1)
    return np.array(f1_05), np.array(f1_best)

def precision_recall(y, proba):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, proba)
    return p, r, t

def main():
    data_path = Path(r"c:\Users\yanch\Desktop\人工智能\project2\traindata_clean.csv")
    label_path = Path(r"c:\Users\yanch\Desktop\人工智能\project2\trainlable.txt")
    df = pd.read_csv(data_path)
    labels = pd.read_csv(label_path, header=None, names=["label"]) 
    df["label"] = labels["label"].astype(int)
    num_cols = ["age","fnlwgt","education.num","capital.gain","capital.loss","hours.per.week"]
    cat_cols = ["workclass","education","marital.status","occupation","relationship","race","sex","native.country"]
    X = df[cat_cols + num_cols]
    y = df["label"].values
    X_train, X_val, y_train_local, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    global y_train
    y_train = y_train_local

    groups = [
        ("noES_0.5_target", False, "target", "0.5"),
        ("ES_0.5_target", True, "target", "0.5"),
        ("noES_best_target", False, "target", "best"),
        ("noES_0.5_onehot", False, "onehot", "0.5"),
        ("ES_best_target", True, "target", "best"),
        ("ES_0.5_onehot", True, "onehot", "0.5"),
        ("noES_best_onehot", False, "onehot", "best"),
        ("ES_best_onehot", True, "onehot", "best"),
    ]

    curves = {}
    for name, es, enc, thr in groups:
        Xtr, Xva = build_features(X_train, X_val, num_cols, cat_cols, enc)
        f1_05, f1_best = train_curve(Xtr, Xva, y_train, y_val, es)
        curves[name] = f1_05 if thr == "0.5" else f1_best

    out_dir = Path.cwd() / "xgb_output"
    out_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 6))
    for name, series in curves.items():
        plt.plot(series, label=name)
    plt.xlabel("Iteration")
    plt.ylabel("F1 (validation)")
    plt.title("XGBoost ablation: early stopping, threshold, encoding")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "ablation_f1.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    main()

