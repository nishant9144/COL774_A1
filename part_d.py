"""
    python3 part_d.py train               <d1|d2|d3> <train_dir>/ model.pkl
    python3 part_d.py feature_engineering <d1|d2|d3> <test_dir>/  model.pkl features.npy
"""
import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

FS = {"e4_bvp": 64.0, "e4_hr": 1.0, "e4_eda": 4.0, "e4_temp": 4.0,
      "e4_acc": 32.0, "zephyr_ecg": 250.0, "zephyr_acc": 100.0,
      "zephyr_breathing": 25.0}
CLIPS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)
DEGREES = (1, 2)
ALPHAS = np.logspace(0, 6, 20)
MAX_FEATURES = 500


def iter_npz_files(directory):
    return sorted(Path(directory).glob("*.npz"), key=lambda p: p.name)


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
    d = {}
    d[prefix + "_mean"] = np.nanmean(sig, axis=1)
    d[prefix + "_std"] = np.nanstd(sig, axis=1)
    d[prefix + "_min"] = np.nanmin(sig, axis=1)
    d[prefix + "_max"] = np.nanmax(sig, axis=1)
    q = np.nanpercentile(sig, [25, 50, 75], axis=1)
    d[prefix + "_q25"], d[prefix + "_median"], d[prefix + "_q75"] = q[0], q[1], q[2]
    filled = np.where(np.isfinite(sig), sig,
                      np.nanmean(sig, axis=1, keepdims=True))
    diff = np.diff(filled, axis=1)
    d[prefix + "_mad"] = np.abs(diff).mean(axis=1)
    d[prefix + "_rmsdiff"] = np.sqrt((diff ** 2).mean(axis=1))
    d[prefix + "_ac1"] = _lag1_autocorr(filled)
    d[prefix + "_crossrate"] = _cross_rate(filled)
    d[prefix + "_slope"] = _slope(filled, fs)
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


def _temporal_folds(subjects, times, n_fifths=5):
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
    if protocol == "d1":
        kf = KFold(n_splits=5, shuffle=True, random_state=0)
        return list(kf.split(np.arange(n)))
    if protocol == "d2":
        folds = _temporal_folds(subjects, times)
        if folds:
            return folds
    uniq = np.unique(subjects)
    if len(uniq) >= 2:
        gkf = GroupKFold(n_splits=min(5, len(uniq)))
        return list(gkf.split(np.arange(n), y, subjects))
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    return list(kf.split(np.arange(n)))


def _subject_normalize(X, subjects):
    """Z-score every feature within each subject to remove per-subject baselines.

    Applied for d3 (cross-subject) at both train and test time; each subject's
    windows are centred/scaled by that subject's own statistics.
    """
    Xn = X.astype(np.float64, copy=True)
    for s in np.unique(subjects):
        m = subjects == s
        mu = X[m].mean(axis=0)
        sd = X[m].std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Xn[m] = (X[m] - mu) / sd
    return Xn


def _expand(Zs, degree, clip):
    Zc = np.clip(Zs, -clip, clip)
    if degree == 1:
        return Zc
    return np.hstack([Zc ** d for d in range(1, degree + 1)])


def _expanded_names(base_names, degree):
    names = list(base_names)
    for d in range(2, degree + 1):
        names.extend("%s^%d" % (nm, d) for nm in base_names)
    return names


def _nmae(y_true, y_pred):
    c = np.abs(y_true - y_true.mean()).sum()
    if c <= 0:
        return float(np.abs(y_true - y_pred).mean())
    return float(np.abs(y_true - y_pred).sum() / c)


def select_model(Zs, y, folds, clips=CLIPS, degrees=DEGREES, alphas=ALPHAS):
    """Search (clip, degree, alpha) by fold-wise NMAE.

    Per clip the Gram of the highest-degree design is built once; lower degrees
    reuse its leading block, and each fold reuses one Gram across all alphas.
    """
    n, m = Zs.shape
    degrees = [d for d in degrees if m * d < MAX_FEATURES] or [1]
    max_degree = max(degrees)
    best = None

    for clip in clips:
        Xa = np.hstack([np.ones((n, 1)), _expand(Zs, max_degree, clip)])
        G = Xa.T @ Xa
        Xty = Xa.T @ y

        parts = []
        for tr, va in folds:
            Xv, yv = Xa[va], y[va]
            if len(tr) + len(va) == n:      # complement fold: subtract instead
                parts.append((Xv.T @ Xv, Xv.T @ yv, None, None, Xv, yv))
            else:                           # d2 folds ignore the later rows
                Xt = Xa[tr]
                parts.append((None, None, Xt.T @ Xt, Xt.T @ y[tr], Xv, yv))

        for degree in degrees:
            k = m * degree
            R = np.eye(k + 1)
            R[0, 0] = 0.0
            Gd, bd = G[:k + 1, :k + 1], Xty[:k + 1]
            fold_systems = [
                ((Gd - Gv[:k + 1, :k + 1], bd - bv[:k + 1])
                 if Gt is None else (Gt[:k + 1, :k + 1], bt[:k + 1]))
                + (Xv[:, :k + 1], yv)
                for Gv, bv, Gt, bt, Xv, yv in parts
            ]
            for alpha in alphas:
                errs = [_nmae(yv, Xv @ np.linalg.solve(A + alpha * R, b))
                        for A, b, Xv, yv in fold_systems]
                cv = float(np.mean(errs))
                if best is None or cv < best[0]:
                    W = np.linalg.solve(Gd + alpha * R, bd)
                    best = (cv, float(alpha), float(clip), int(degree), W)

    sys.stderr.write("selected clip=%.1f degree=%d alpha=%.4g (CV NMAE=%.4f)\n"
                     % (best[2], best[3], best[1], best[0]))
    return best


def train(protocol, train_dir, model_pkl):
    X, y, subjects, times, names = _collect(train_dir, want_target=True)
    keep = np.isfinite(y)
    X, y, subjects, times = X[keep], y[keep], subjects[keep], times[keep]

    imputer = SimpleImputer(strategy="median").fit(X)
    Xi = imputer.transform(X)
    per_subject = protocol == "d3"
    if per_subject:
        Xi = _subject_normalize(Xi, subjects)
    scaler = StandardScaler().fit(Xi)
    Zs = scaler.transform(Xi)

    folds = build_folds(protocol, y, subjects, times)
    cv, alpha, clip, degree, W = select_model(Zs, y, folds)
    final_names = _expanded_names(names, degree)
    assert len(final_names) < MAX_FEATURES, "feature-count limit"

    state = {
        "format_version": 1,
        "protocol": protocol,
        "intercept": float(W[0]),
        "coef": np.asarray(W[1:], dtype=np.float64).ravel(),
        "feature_names": final_names,
        "preprocessing_state": {
            "imputer": imputer, "scaler": scaler,
            "base_feature_names": list(names),
            "clip_std": clip, "degree": degree,
            "alpha": alpha, "cv_nmae": cv,
            "per_subject": per_subject,
        },
    }
    assert len(state["coef"]) == len(state["feature_names"])
    with open(model_pkl, "wb") as f:
        pickle.dump(state, f)


def feature_engineering(protocol, test_dir, model_pkl, features_npy):
    with open(model_pkl, "rb") as f:
        state = pickle.load(f)
    prep = state["preprocessing_state"]

    X, _, subjects, _, names = _collect(test_dir, want_target=False)
    X = _align(X, names, prep["base_feature_names"])
    Xi = prep["imputer"].transform(X)
    if prep.get("per_subject"):
        Xi = _subject_normalize(Xi, subjects)
    Zs = prep["scaler"].transform(Xi)
    Z = _expand(Zs, prep["degree"], prep["clip_std"])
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
