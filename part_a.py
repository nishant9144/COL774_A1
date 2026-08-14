"""
    python3 part_a.py train.csv test.csv predictions.txt weights.txt

Deterministic ordinary least squares via the normal equations:
    W = (X^T X)^{-1} X^T Y
X is the design matrix with a leading column of ones (intercept).
Features are used in EXACTLY the file order;
"""
import sys
import numpy as np
import pandas as pd

TARGET = "hr"


def load_xy(train_csv, test_csv):
    """Return (X_train, y_train, X_test) as float64."""
    tr = pd.read_csv(train_csv)
    if TARGET in tr.columns:
        feat_cols = [c for c in tr.columns if c != TARGET]
        y = tr[TARGET].to_numpy(dtype=np.float64)
    else:                                   # fallback: target is the last column
        feat_cols = list(tr.columns[:-1])
        y = tr.iloc[:, -1].to_numpy(dtype=np.float64)
    X = tr[feat_cols].to_numpy(dtype=np.float64)

    te = pd.read_csv(test_csv)
    Xt = te[feat_cols].to_numpy(dtype=np.float64)
    return X, y, Xt


def augment(X):
    """intercept column becomes W[0]."""
    return np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), X])


def solve_ols(Xa, y):
    """W = (Xa^T Xa)^{-1} Xa^T y."""
    A = Xa.T @ Xa
    b = Xa.T @ y
    return np.linalg.inv(A) @ b


def write_column(path, values, fmt="%.10f"):
    with open(path, "w") as f:
        for v in np.asarray(values, dtype=np.float64).ravel():
            f.write((fmt % v) + "\n")


def main(train_csv, test_csv, pred_path, weights_path):
    X, y, Xt = load_xy(train_csv, test_csv)
    W = solve_ols(augment(X), y)            # W[0] = intercept
    preds = augment(Xt) @ W
    write_column(pred_path, preds)          # one prediction per test row
    write_column(weights_path, W)           # intercept, then coefficients


if __name__ == "__main__":
    _, train_csv, test_csv, predictions_txt, weights_txt = sys.argv
    main(train_csv, test_csv, predictions_txt, weights_txt)
