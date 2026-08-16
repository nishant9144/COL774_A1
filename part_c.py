"""
COL 774 - Assignment 1, Part (c): Feature Engineering for HR  [10 pts, competitive]

    python3 part_c.py train.csv test.csv predictions.txt

Approach (all numpy; no numpy.fft, no scipy/tsfresh/etc., no PCA; final model
LINEAR). On this data the E4 heart rate is an activity-driven 10-second average,
and the BVP pulse rate is NOT cleanly recoverable, so we do NOT try to read a
rate off the BVP. Instead we use:
  * whole-window summary statistics of BVP, the three accelerometer axes, the
    accelerometer magnitude, and EDA  (activity + arousal + amplitude);
  * BVP signal-QUALITY features: how periodic the band-passed pulse is
    (autocorrelation peak/mean) -- a clean periodic pulse means rest -> low HR;
  * a degree-3 per-feature polynomial expansion of the standardized features,
    because HR-vs-activity is a saturating (nonlinear) curve and a linear model
    needs the extra basis to fit it.
Model: ridge regression with K-fold cross-validation for lambda (the Part (b)
closed form  W = (XtX + lam*R)^-1 XtY, intercept unregularized), hand-rolled so
Part (c) is fully self-contained. Impute (train median) + standardize (train
mean/std) are fit on TRAIN only. Budget: 30 min / 24 GB (Kaggle, T4).

Column layout per 1 s block (10 blocks, oldest first): acc_x[32], acc_y[32],
acc_z[32], bvp[64], eda[4] = 164 -> 1640; concatenating blocks in order gives
the chronological full-length signals.
"""
import sys
import numpy as np
import pandas as pd

TARGET = "hr"
BLOCK = 164
FS_BVP, FS_ACC, FS_EDA = 64.0, 32.0, 4.0


# --------------------------- signal reconstruction -------------------------
def split_signals(X):
    """(n, 1640) -> chronological signals via index math (respects column order)."""
    n, m = X.shape
    nb = m // BLOCK
    B = X.reshape(n, nb, BLOCK)
    acc_x = B[:, :, 0:32].reshape(n, -1)
    acc_y = B[:, :, 32:64].reshape(n, -1)
    acc_z = B[:, :, 64:96].reshape(n, -1)
    bvp = B[:, :, 96:160].reshape(n, -1)
    eda = B[:, :, 160:164].reshape(n, -1)
    return acc_x, acc_y, acc_z, bvp, eda


# --------------------------- small numpy helpers ---------------------------
def _movavg(x, w):
    """Vectorized centered moving average (edges shrink the window)."""
    n, L = x.shape
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), x], axis=1), axis=1)
    lo = np.clip(np.arange(L) - w // 2, 0, L)
    hi = np.clip(np.arange(L) - w // 2 + w, 0, L)
    return (c[:, hi] - c[:, lo]) / (hi - lo)


def _slope(sig, fs):
    """Least-squares slope of each row against time (seconds)."""
    L = sig.shape[1]
    t = np.arange(L) / fs
    t = t - t.mean()
    return (sig - sig.mean(axis=1, keepdims=True)) @ t / (t @ t)


def _row_corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1)) + 1e-12
    return num / den


# ------------------------------- features ----------------------------------
def basic_stats(sig, prefix, fs):
    """~14 whole-window summary features for one signal (dict name -> (n,))."""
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
    d[prefix + "_mad"] = np.abs(diff).mean(axis=1)
    d[prefix + "_rms_diff"] = np.sqrt((diff ** 2).mean(axis=1))
    d[prefix + "_slope"] = _slope(sig, fs)
    return d


def bvp_quality(bvp, fs=FS_BVP):
    """Signal-quality + amplitude features of the band-passed (~0.6-4 Hz) BVP.
    * periodicity (autocorr peak/mean): clean periodic pulse -> rest -> low HR;
    * amplitude ENVELOPE (moving mean of |bp|): perfusion/contact proxy.
    We do NOT convert periodicity to a rate -- the rate is not reliably
    recoverable from this BVP."""
    bp = _movavg(bvp, 16) - _movavg(bvp, 107)          # time-domain bandpass
    xz = bp - bp.mean(axis=1, keepdims=True)
    var = (xz ** 2).mean(axis=1) + 1e-9
    L = xz.shape[1]
    lags = np.arange(18, 107)                           # ~42..213 bpm periods
    ac = np.empty((bvp.shape[0], lags.size))
    for j, lag in enumerate(lags):
        ac[:, j] = (xz[:, :L - lag] * xz[:, lag:]).mean(axis=1)
    ac /= var[:, None]
    env = _movavg(np.abs(bp), 32)                       # amplitude envelope
    return {
        "bvp_ac_peak": ac.max(axis=1), "bvp_ac_mean": ac.mean(axis=1),
        "bvpenv_mean": env.mean(axis=1), "bvpenv_std": env.std(axis=1),
        "bvpenv_min": env.min(axis=1), "bvpenv_max": env.max(axis=1),
        "bvpenv_slope": _slope(env, fs),
    }


def build_features(X):
    acc_x, acc_y, acc_z, bvp, eda = split_signals(X)
    mag = np.sqrt(acc_x ** 2 + acc_y ** 2 + acc_z ** 2)

    feats = {}
    feats.update(basic_stats(bvp, "bvp", FS_BVP))
    feats.update(bvp_quality(bvp))
    feats.update(basic_stats(acc_x, "accx", FS_ACC))
    feats.update(basic_stats(acc_y, "accy", FS_ACC))
    feats.update(basic_stats(acc_z, "accz", FS_ACC))
    feats.update(basic_stats(mag, "accmag", FS_ACC))
    feats.update(basic_stats(eda, "eda", FS_EDA))
    feats["acc_xy_corr"] = _row_corr(acc_x, acc_y)
    feats["acc_xz_corr"] = _row_corr(acc_x, acc_z)
    feats["acc_yz_corr"] = _row_corr(acc_y, acc_z)

    # log-energies: energies are heavy-tailed; log gives the polynomial basis
    # a better-behaved axis for the saturating HR-vs-activity relationship
    jerk = np.diff(mag, axis=1)
    feats["log_accmag_energy"] = np.log1p((mag ** 2).mean(axis=1))
    feats["log_bvp_energy"] = np.log1p((bvp ** 2).mean(axis=1))
    feats["log_jerk_energy"] = np.log1p((jerk ** 2).mean(axis=1))
    feats["log_eda_mean"] = np.log1p(np.maximum(eda.mean(axis=1), 0.0))

    names = list(feats.keys())
    F = np.column_stack([feats[k] for k in names]).astype(np.float64)
    F[~np.isfinite(F)] = np.nan                        # imputer handles gaps
    return F, names


# --------------------- model: Part (b) ridge + K-fold CV -------------------
def _expand(Z, degree):
    """Per-feature polynomial basis [Z, Z^2, ..., Z^degree]. Z is clipped to
    a sane range first so cubes of standardized outliers can't explode."""
    Z = np.clip(Z, -8.0, 8.0)
    return np.hstack([Z ** k for k in range(1, degree + 1)])


def fit_ridge_cv(F, y, lambdas, degree=3, n_folds=5, metric="nmae", seed=0):
    """Impute (train median) + standardize (train mean/std) + degree-D expansion,
    then choose lambda by K-fold CV with the Part (b) closed form (intercept in
    column 0, unregularized). Returns a state dict used by predict()."""
    med = np.nanmedian(F, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Fi = np.where(np.isfinite(F), F, med)
    mu = Fi.mean(axis=0)
    sd = Fi.std(axis=0)
    sd[sd == 0] = 1.0

    Z = _expand((Fi - mu) / sd, degree)
    n, k = Z.shape
    Xa = np.hstack([np.ones((n, 1)), Z])
    R = np.eye(k + 1)
    R[0, 0] = 0.0
    G = Xa.T @ Xa                                       # built once (Part b trick)
    Xty = Xa.T @ y
    folds = np.array_split(np.random.default_rng(seed).permutation(n), n_folds)

    best = None
    for lam in lambdas:
        errs = []
        for fk in folds:
            A = G - Xa[fk].T @ Xa[fk]                   # Gram of the other folds
            b = Xty - Xa[fk].T @ y[fk]
            W = np.linalg.inv(A + lam * R) @ b
            pr, yk = Xa[fk] @ W, y[fk]
            c = yk - yk.mean()
            err = (np.abs(yk - pr).sum() / np.abs(c).sum()) if metric == "nmae" \
                  else (((yk - pr) ** 2).sum() / (c ** 2).sum())
            errs.append(err)
        cv = float(np.mean(errs))
        if best is None or cv < best[0]:                # keep first lambda on ties
            best = (cv, lam)

    W = np.linalg.inv(G + best[1] * R) @ Xty            # refit on all train
    rng = float(y.max() - y.min())
    return {"med": med, "mu": mu, "sd": sd, "degree": degree, "W": W,
            "lambda": best[1],
            "ylo": float(y.min()) - 0.1 * rng,          # clip bounds: guard the
            "yhi": float(y.max()) + 0.1 * rng}          # polynomial extrapolation


def predict(state, F):
    Fi = np.where(np.isfinite(F), F, state["med"])
    Z = _expand((Fi - state["mu"]) / state["sd"], state["degree"])
    pred = np.hstack([np.ones((F.shape[0], 1)), Z]) @ state["W"]
    return np.clip(pred, state["ylo"], state["yhi"])   # bound poly extrapolation


# --------------------------------- main ------------------------------------
def main(train_csv, test_csv, pred_path):
    tr = pd.read_csv(train_csv)
    feat_cols = [c for c in tr.columns if c != TARGET]
    Xtr = tr[feat_cols].to_numpy(dtype=np.float64)
    ytr = tr[TARGET].to_numpy(dtype=np.float64)
    Xte = pd.read_csv(test_csv)[feat_cols].to_numpy(dtype=np.float64)

    Ftr, _ = build_features(Xtr)
    Fte, _ = build_features(Xte)

    state = fit_ridge_cv(Ftr, ytr, lambdas=np.logspace(-3, 5, 40),
                         degree=3, n_folds=5, metric="nmae")
    preds = predict(state, Fte)

    with open(pred_path, "w") as f:
        for v in preds:
            f.write("%.10f\n" % v)


if __name__ == "__main__":
    _, train_csv, test_csv, predictions_txt = sys.argv
    main(train_csv, test_csv, predictions_txt)