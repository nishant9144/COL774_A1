"""

    python3 part_b.py train.csv test.csv folds.txt regularization.txt \
        predictions.txt weights.txt bestlambda.txt crossvalidation_errors.txt

Ridge closed form (intercept NOT regularized):
    W_lambda = (X^T X + lambda*R)^{-1} X^T Y ,   R = diag(0,1,...,1)
5-fold CV over the candidate lambdas -> pick smallest CV-NMSE
(ties: first in regularization.txt) -> retrain on ALL data -> predict test.csv.
"""
import re
import sys
import numpy as np
import pandas as pd

TARGET = "hr"


# ----------------------------- data I/O ------------------------------------
def load_xy(train_csv, test_csv):
    tr = pd.read_csv(train_csv)
    if TARGET in tr.columns:
        feat_cols = [c for c in tr.columns if c != TARGET]
        y = tr[TARGET].to_numpy(dtype=np.float64)
    else:
        feat_cols = list(tr.columns[:-1])
        y = tr.iloc[:, -1].to_numpy(dtype=np.float64)
    X = tr[feat_cols].to_numpy(dtype=np.float64)
    te = pd.read_csv(test_csv)
    Xt = te[feat_cols].to_numpy(dtype=np.float64)
    return X, y, Xt


def load_candidates(reg_path):
    """Return list of (raw_string, float) preserving file order."""
    out = []
    with open(reg_path) as f:
        for line in f:
            s = line.strip()
            if s:
                out.append((s, float(s)))
    return out


def load_folds(folds_path, n):
    """Parse the fold ENDING INDICES into contiguous fold index-arrays F0...F4."""

    with open(folds_path) as f:
        ends = [int(t) for t in re.findall(r"-?\d+", f.read())]
    if not ends:
        raise ValueError("no fold indices found in %s" % folds_path)
    if any(ends[i] > ends[i + 1] for i in range(len(ends) - 1)):
        ends = list(np.cumsum(ends))        # values were per-fold sizes
    declared_last = ends[-1]
    bounds = list(ends)
    bounds[-1] = n                          # guarantee full coverage of [0, n)
    if declared_last != n:
        sys.stderr.write(
            "WARN part_b: folds file last end=%d but this train.csv has n=%d "
            "rows; using n. Make sure the folds file matches this train.csv.\n"
            % (declared_last, n))
    starts = [0] + bounds[:-1]
    return [np.arange(starts[k], bounds[k]) for k in range(len(bounds))]


def write_column(path, values, fmt="%.10f"):
    with open(path, "w") as f:
        for v in np.asarray(values, dtype=np.float64).ravel():
            f.write((fmt % v) + "\n")


# --------------------------- ridge / CV ------------------------------------
def ridge_solve(A, b, lam, R):
    return np.linalg.inv(A + lam * R) @ b


def nmse(y_true, y_pred):
    denom = np.sum((y_true - y_true.mean()) ** 2)
    return np.sum((y_true - y_pred) ** 2) / denom


def cv_nmse_for_lambda(Xa, y, folds, lam, R, G, Xty):
    """Mean fold-wise NMSE. Uses G = Xa^T Xa and Xty = Xa^T y computed once."""
    scores = []
    for fk in folds:
        Xk, yk = Xa[fk], y[fk]
        A = G - Xk.T @ Xk                   # Gram of the training rows (I \ F_k)
        b = Xty - Xk.T @ yk
        W = ridge_solve(A, b, lam, R)
        scores.append(nmse(yk, Xk @ W))
    return float(np.mean(scores))


def main(train_csv, test_csv, folds_path, reg_path, pred_path, weights_path, bestlambda_path, cverr_path):
    X, y, Xt = load_xy(train_csv, test_csv)
    n, m = X.shape
    Xa = np.hstack([np.ones((n, 1)), X])
    Xat = np.hstack([np.ones((Xt.shape[0], 1)), Xt])

    R = np.eye(m + 1)
    R[0, 0] = 0.0                           # do not regularize the intercept
    G = Xa.T @ Xa
    Xty = Xa.T @ y

    folds = load_folds(folds_path, n)
    candidates = load_candidates(reg_path)

    rows, best = [], None                   # best = (cv, order_idx, raw, val)
    for i, (raw, lam) in enumerate(candidates):
        cv = cv_nmse_for_lambda(Xa, y, folds, lam, R, G, Xty)
        rows.append((raw, cv))
        if best is None or cv < best[0]:     # strict '<' keeps the FIRST on ties
            best = (cv, i, raw, lam)

    best_raw, best_lam = best[2], best[3]
    W = ridge_solve(G, Xty, best_lam, R)     # retrain on all data
    preds = Xat @ W

    write_column(pred_path, preds)
    write_column(weights_path, W)
    with open(bestlambda_path, "w") as f:
        f.write(best_raw + "\n")
    with open(cverr_path, "w") as f:
        for raw, cv in rows:
            f.write("%s,%.6f\n" % (raw, cv))


if __name__ == "__main__":
    (_, train_csv, test_csv, folds_txt, reg_txt,
     predictions_txt, weights_txt, bestlambda_txt, cverr_txt) = sys.argv
    main(train_csv, test_csv, folds_txt, reg_txt,
         predictions_txt, weights_txt, bestlambda_txt, cverr_txt)
