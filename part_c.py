"""
    python3 part_c.py train.csv test.csv predictions.txt
"""
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV

warnings.filterwarnings("ignore")
TARGET = "hr"
BLOCK = 164                                 # features per 1 s block
FS_BVP, FS_ACC, FS_EDA = 64.0, 32.0, 4.0


# --------------------------- signal reconstruction -------------------------
def split_signals(X):
    """(n, 1640) -> chronological signals. Uses index math (never column names)
    so the exact required column order is respected."""
    n, m = X.shape
    nb = m // BLOCK                          # 10 blocks for m = 1640
    B = X.reshape(n, nb, BLOCK)
    acc_x = B[:, :, 0:32].reshape(n, -1)
    acc_y = B[:, :, 32:64].reshape(n, -1)
    acc_z = B[:, :, 64:96].reshape(n, -1)
    bvp = B[:, :, 96:160].reshape(n, -1)
    eda = B[:, :, 160:164].reshape(n, -1)
    return acc_x, acc_y, acc_z, bvp, eda


# --------------------------- feature helpers -------------------------------
def _slope(sig, fs):
    """Least-squares slope per row against time (seconds)."""
    L = sig.shape[1]
    t = np.arange(L) / fs
    t = t - t.mean()
    return (sig - sig.mean(axis=1, keepdims=True)) @ t / (t @ t)


def basic_stats(sig, prefix, fs):
    """~14 summary features per signal. Returns (dict name->(n,) array)."""
    d = {}
    d[prefix + "_mean"] = sig.mean(axis=1)
    d[prefix + "_std"] = sig.std(axis=1)
    d[prefix + "_min"] = sig.min(axis=1)
    d[prefix + "_max"] = sig.max(axis=1)
    d[prefix + "_range"] = d[prefix + "_max"] - d[prefix + "_min"]
    q = np.quantile(sig, [0.25, 0.5, 0.75], axis=1)
    d[prefix + "_q25"], d[prefix + "_median"], d[prefix + "_q75"] = q[0], q[1], q[2]
    d[prefix + "_iqr"] = q[2] - q[0]
    d[prefix + "_energy"] = (sig ** 2).mean(axis=1)
    d[prefix + "_absmean"] = np.abs(sig).mean(axis=1)
    diff = np.diff(sig, axis=1)
    d[prefix + "_mad"] = np.abs(diff).mean(axis=1)       # mean abs 1st diff
    d[prefix + "_rms_diff"] = np.sqrt((diff ** 2).mean(axis=1))
    d[prefix + "_slope"] = _slope(sig, fs)
    return d


def bvp_pulse_features(bvp, fs=FS_BVP):
    """Autocorrelation-based pulse rate over a physiological lag range.
    Returns HR estimate (bpm), the peak autocorrelation, and its lag."""
    n, L = bvp.shape
    x = bvp - bvp.mean(axis=1, keepdims=True)
    var = (x ** 2).mean(axis=1) + 1e-12
    lags = np.arange(16, 128)               # 64*60/lag -> ~30..240 bpm
    ac = np.empty((n, lags.size))
    for j, lag in enumerate(lags):
        ac[:, j] = (x[:, :L - lag] * x[:, lag:]).mean(axis=1)
    ac /= var[:, None]
    best = np.argmax(ac, axis=1)
    best_lag = lags[best].astype(np.float64)
    return {
        "bvp_hr_est": 60.0 * fs / best_lag,
        "bvp_ac_peak": ac[np.arange(n), best],
        "bvp_ac_lag": best_lag,
    }


def build_features(X):
    acc_x, acc_y, acc_z, bvp, eda = split_signals(X)
    mag = np.sqrt(acc_x ** 2 + acc_y ** 2 + acc_z ** 2)      # accel magnitude

    feats = {}
    feats.update(basic_stats(bvp, "bvp", FS_BVP))
    feats.update(bvp_pulse_features(bvp))
    feats.update(basic_stats(acc_x, "accx", FS_ACC))
    feats.update(basic_stats(acc_y, "accy", FS_ACC))
    feats.update(basic_stats(acc_z, "accz", FS_ACC))
    feats.update(basic_stats(mag, "accmag", FS_ACC))
    feats.update(basic_stats(eda, "eda", FS_EDA))

    # cheap axis interactions (movement coupling)
    feats["acc_xy_corr"] = _row_corr(acc_x, acc_y)
    feats["acc_xz_corr"] = _row_corr(acc_x, acc_z)
    feats["acc_yz_corr"] = _row_corr(acc_y, acc_z)

    names = list(feats.keys())
    F = np.column_stack([feats[k] for k in names]).astype(np.float64)
    F[~np.isfinite(F)] = np.nan             # let the imputer handle any gaps
    return F, names


def _row_corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1)) + 1e-12
    return num / den


# --------------------------------- main ------------------------------------
def main(train_csv, test_csv, pred_path):
    tr = pd.read_csv(train_csv)
    feat_cols = [c for c in tr.columns if c != TARGET]
    Xtr = tr[feat_cols].to_numpy(dtype=np.float64)
    ytr = tr[TARGET].to_numpy(dtype=np.float64)
    Xte = pd.read_csv(test_csv)[feat_cols].to_numpy(dtype=np.float64)

    Ftr, _ = build_features(Xtr)
    Fte, _ = build_features(Xte)

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 4, 30))),
    ])
    model.fit(Ftr, ytr)
    preds = model.predict(Fte)

    with open(pred_path, "w") as f:
        for v in preds:
            f.write("%.10f\n" % v)


if __name__ == "__main__":
    _, train_csv, test_csv, predictions_txt = sys.argv
    main(train_csv, test_csv, predictions_txt)
