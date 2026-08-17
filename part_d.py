"""
COL 774 - Assignment 1, Part (d): CGM Glucose Estimation  [15 pts, competitive]

    python3 part_d.py train               <d1|d2|d3> <train_dir>/ model.pkl
    python3 part_d.py feature_engineering <d1|d2|d3> <test_dir>/  model.pkl features.npy

Spec compliance:
  * Reads ONLY *.npz directly inside the supplied directory, lexicographic
    filename order, concatenated preserving within-file row order; output rows
    follow exactly this order (never drop/reorder/duplicate test rows).
  * One file at a time; each modality accessed once and freed (<= 24 GB).
  * Final features: impute(train median) -> standardize(train mean/std) ->
    clip to +-CLIP_STD. The clip is part of the saved transform: the evaluator
    computes w0 + Z @ w with NO post-processing, so bounding features is the
    only legal way to bound extrapolation. Ridge is trained on this exact
    final representation; intercept/coef are directly in mg/dL.
  * PROTOCOL-AWARE alpha selection (PDF: local validation "should preserve
    the intended splitting protocol"):
      d1 random within-subject  -> shuffled 5-fold CV
      d2 temporal within-subject-> per-subject expanding-window temporal folds
                                   (train strictly earlier, validate later)
      d3 cross-subject          -> GroupKFold on subject_id
    scored by fold-wise NMAE (the graded metric). subject_id/timestamp are
    used ONLY to build validation folds -- never as features.
  * Alpha grid extends to 1e7 so ridge can shrink toward the mean predictor
    when CV finds nothing that generalizes (protects d3 from NMAE > 1).
  * Pickle: exactly the mandatory keys; < 500 features; no raw data stored.
"""
import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

FS = {"e4_bvp": 64.0, "e4_hr": 1.0, "e4_eda": 4.0, "e4_temp": 4.0,
      "e4_acc": 32.0, "zephyr_ecg": 250.0, "zephyr_acc": 100.0,
      "zephyr_breathing": 25.0}
CLIP_STD = 8.0
ALPHAS = np.logspace(-2, 7, 28)      # up to 1e7: near-mean fallback reachable
MAX_FEATURES = 500


def iter_npz_files(directory):
    return sorted(Path(directory).glob("*.npz"), key=lambda p: p.name)


# ----------------------------- feature helpers ------------------------------
def _slope(sig, fs):
    L = sig.shape[1]
    t = np.arange(L) / fs
    t = t - t.mean()
    return (sig - sig.mean(axis=1, keepdims=True)) @ t / (t @ t)


def _cross_rate(sig):
    c = sig - sig.mean(axis=1, keepdims=True)
    return (np.diff(np.signbit(c), axis=1) != 0).sum(axis=1).astype(np.float64)


def _lag1_autocorr(sig):
    c = sig - sig.mean(axis=1, keepdims=True)
    num = (c[:, :-1] * c[:, 1:]).mean(axis=1)
    den = (c ** 2).mean(axis=1) + 1e-12
    return num / den


def nan_stats(sig, prefix, fs):
    """NaN-aware summary + dynamics features for an (N, L) signal."""
    d = {}
    d[prefix + "_mean"] = np.nanmean(sig, axis=1)
    d[prefix + "_std"] = np.nanstd(sig, axis=1)
    d[prefix + "_min"] = np.nanmin(sig, axis=1)
    d[prefix + "_max"] = np.nanmax(sig, axis=1)
    d[prefix + "_range"] = d[prefix + "_max"] - d[prefix + "_min"]
    q = np.nanpercentile(sig, [25, 50, 75], axis=1)
    d[prefix + "_q25"], d[prefix + "_median"], d[prefix + "_q75"] = q[0], q[1], q[2]
    d[prefix + "_iqr"] = q[2] - q[0]
    d[prefix + "_energy"] = np.nanmean(sig ** 2, axis=1)
    filled = np.where(np.isfinite(sig), sig,
                      np.nanmean(sig, axis=1, keepdims=True))
    diff = np.diff(filled, axis=1)
    d[prefix + "_mad"] = np.abs(diff).mean(axis=1)
    d[prefix + "_rmsdiff"] = np.sqrt((diff ** 2).mean(axis=1))   # RMSSD-like
    d[prefix + "_ac1"] = _lag1_autocorr(filled)                  # smoothness
    d[prefix + "_crossrate"] = _cross_rate(filled)
    d[prefix + "_slope"] = _slope(filled, fs)
    # 5-minute trend toward the CGM reading: last fifth minus first fifth
    k = max(1, sig.shape[1] // 5)
    d[prefix + "_trend"] = (np.nanmean(sig[:, -k:], axis=1)
                            - np.nanmean(sig[:, :k], axis=1))
    return d


def make_features(data):
    feats, keys = {}, set(data.files)

    def get(name):
        return np.asarray(data[name], dtype=np.float64) if name in keys else None

    for name in ("e4_bvp", "e4_hr", "e4_eda", "e4_temp",
                 "zephyr_ecg", "zephyr_breathing"):
        sig = get(name)
        if sig is not None:
            feats.update(nan_stats(sig, name, FS[name]))
            del sig

    for name in ("e4_acc", "zephyr_acc"):
        acc = get(name)
        if acc is not None and acc.ndim == 3:
            mag = np.sqrt(np.nansum(acc ** 2, axis=2))
            feats.update(nan_stats(mag, name + "_mag", FS[name]))
            for axis in range(acc.shape[2]):
                feats[name + "_ax%d_mean" % axis] = np.nanmean(acc[:, :, axis], axis=1)
                feats[name + "_ax%d_std" % axis] = np.nanstd(acc[:, :, axis], axis=1)
            del acc, mag

    names = sorted(feats.keys())
    F = np.column_stack([feats[k] for k in names]).astype(np.float64)
    F[~np.isfinite(F)] = np.nan
    return F, names


def _align(F, names, ref_names):
    if names == ref_names:
        return F
    pos = {nm: i for i, nm in enumerate(names)}
    cols = [F[:, pos[nm]] if nm in pos else np.full(F.shape[0], np.nan)
            for nm in ref_names]
    return np.column_stack(cols)


def _collect(directory, want_target):
    """Features (spec order) + subject ids + timestamps (+ targets)."""
    F_all, y_all, s_all, t_all, ref = [], [], [], [], None
    row0 = 0
    for path in iter_npz_files(directory):
        with np.load(path, allow_pickle=False) as data:
            F, names = make_features(data)
            n = F.shape[0]
            if ref is None:
                ref = names
            F_all.append(_align(F, names, ref))
            keys = set(data.files)
            s_all.append(np.asarray(data["subject_id"]).astype(str)
                         if "subject_id" in keys else np.full(n, path.stem))
            if "timestamp" in keys:
                try:
                    t = np.asarray(data["timestamp"], dtype=np.float64)
                except (TypeError, ValueError):
                    t = row0 + np.arange(n, dtype=np.float64)
            else:
                t = row0 + np.arange(n, dtype=np.float64)
            t_all.append(t)
            if want_target:
                y_all.append(np.asarray(data["glucose"], dtype=np.float64))
            row0 += n
    if not F_all:
        raise SystemExit("no .npz files found in %s" % directory)
    X = np.vstack(F_all)
    subjects = np.concatenate(s_all)
    times = np.concatenate(t_all)
    y = np.concatenate(y_all) if want_target else None
    return X, y, subjects, times, ref


# ------------------------------ model selection -----------------------------
def _temporal_folds(subjects, times, n_fifths=5):
    """Per-subject expanding-window folds: order each subject's rows by time,
    bin into fifths; validate on fifth k using ONLY strictly-earlier fifths
    for training (k = 2, 3, 4). Preserves the d2 protocol."""
    fifth = np.zeros(len(subjects), dtype=int)
    for s in np.unique(subjects):
        m = np.where(subjects == s)[0]
        o = m[np.argsort(times[m], kind="stable")]
        fifth[o] = (np.arange(len(o)) * n_fifths) // max(len(o), 1)
    folds = []
    for k in range(2, n_fifths):
        tr = np.where(fifth < k)[0]
        va = np.where(fifth == k)[0]
        if len(tr) and len(va):
            folds.append((tr, va))
    return folds


def build_folds(protocol, y, subjects, times):
    n = len(y)
    if protocol == "d1":                                # random within-subject
        kf = KFold(n_splits=5, shuffle=True, random_state=0)
        return list(kf.split(np.arange(n)))
    if protocol == "d2":                                # temporal within-subject
        folds = _temporal_folds(subjects, times)
        if folds:
            return folds
    # d3 (and fallback): cross-subject grouped folds
    uniq = np.unique(subjects)
    if len(uniq) >= 2:
        gkf = GroupKFold(n_splits=min(5, len(uniq)))
        return list(gkf.split(np.arange(n), y, subjects))
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    return list(kf.split(np.arange(n)))


def select_alpha(Z, y, folds, alphas=ALPHAS):
    """Ridge alpha by CV over the supplied protocol-matched folds, scored by
    fold-wise NMAE (the graded metric). Ties keep the first alpha."""
    best = None
    for a in alphas:
        errs = []
        for tr, va in folds:
            model = Ridge(alpha=a).fit(Z[tr], y[tr])
            p = model.predict(Z[va])
            denom = np.abs(y[va] - y[va].mean()).sum()
            errs.append(np.abs(y[va] - p).sum() / denom if denom > 0
                        else np.abs(y[va] - p).mean())
        cv = float(np.mean(errs))
        if best is None or cv < best[0]:
            best = (cv, float(a))
    sys.stderr.write("selected alpha=%.4g (CV NMAE=%.4f)\n" % (best[1], best[0]))
    return best[1]


# ---------------------------------- modes -----------------------------------
def train(protocol, train_dir, model_pkl):
    X, y, subjects, times, names = _collect(train_dir, want_target=True)
    keep = np.isfinite(y)                        # drop unlabeled TRAIN rows only
    X, y, subjects, times = X[keep], y[keep], subjects[keep], times[keep]

    imputer = SimpleImputer(strategy="median").fit(X)
    scaler = StandardScaler().fit(imputer.transform(X))
    Z = np.clip(scaler.transform(imputer.transform(X)), -CLIP_STD, CLIP_STD)

    assert Z.shape[1] == len(names) < MAX_FEATURES, "feature-count limit"
    folds = build_folds(protocol, y, subjects, times)
    alpha = select_alpha(Z, y, folds)
    model = Ridge(alpha=alpha).fit(Z, y)         # target in raw mg/dL

    state = {
        "format_version": 1,
        "protocol": protocol,
        "intercept": float(model.intercept_),
        "coef": np.asarray(model.coef_, dtype=np.float64).ravel(),
        "feature_names": list(names),
        "preprocessing_state": {
            "imputer": imputer, "scaler": scaler,
            "clip_std": CLIP_STD, "feature_names": list(names),
            "alpha": alpha,
        },
    }
    assert len(state["coef"]) == len(state["feature_names"])
    with open(model_pkl, "wb") as f:
        pickle.dump(state, f)


def feature_engineering(protocol, test_dir, model_pkl, features_npy):
    with open(model_pkl, "rb") as f:
        state = pickle.load(f)
    prep = state["preprocessing_state"]
    ref_names = state["feature_names"]

    X, _, _, _, names = _collect(test_dir, want_target=False)
    X = _align(X, names, ref_names)
    Z = prep["scaler"].transform(prep["imputer"].transform(X))
    Z = np.clip(Z, -prep["clip_std"], prep["clip_std"])
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    assert Z.ndim == 2 and Z.shape[1] == len(state["coef"])
    assert np.isfinite(Z).all()
    np.save(features_npy, Z)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "train":
        _, _, proto, train_directory, model_file = sys.argv
        train(proto, train_directory, model_file)
    elif mode == "feature_engineering":
        _, _, proto, test_directory, model_file, features_file = sys.argv
        feature_engineering(proto, test_directory, model_file, features_file)
    else:
        sys.exit("mode must be 'train' or 'feature_engineering'")