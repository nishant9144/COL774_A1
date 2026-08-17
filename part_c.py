import sys
import numpy as np
import pandas as pd

TARGET = "hr"
BLOCK = 164
FS_BVP, FS_ACC, FS_EDA = 64.0, 32.0, 4.0

def split_signals(X):
    n, m = X.shape
    nb = m // BLOCK
    B = X.reshape(n, nb, BLOCK)
    acc_x = B[:, :, 0:32].reshape(n, -1)
    acc_y = B[:, :, 32:64].reshape(n, -1)
    acc_z = B[:, :, 64:96].reshape(n, -1)
    bvp = B[:, :, 96:160].reshape(n, -1)
    eda = B[:, :, 160:164].reshape(n, -1)
    return acc_x, acc_y, acc_z, bvp, eda


def _movavg(x, w):
    n, L = x.shape
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), x], axis=1), axis=1)
    lo = np.clip(np.arange(L) - w // 2, 0, L)
    hi = np.clip(np.arange(L) - w // 2 + w, 0, L)
    return (c[:, hi] - c[:, lo]) / (hi - lo)


def _bandpass(x, fast, slow):
    return _movavg(x, fast) - _movavg(x, slow)


def _slope(sig, fs):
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


def basic_stats(sig, prefix, fs):
    d = {}
    d[prefix + "_mean"] = sig.mean(axis=1)
    d[prefix + "_std"] = sig.std(axis=1)
    d[prefix + "_min"] = sig.min(axis=1)
    d[prefix + "_max"] = sig.max(axis=1)
    q = np.quantile(sig, [0.25, 0.5, 0.75], axis=1)
    d[prefix + "_q25"], d[prefix + "_median"], d[prefix + "_q75"] = q[0], q[1], q[2]
    d[prefix + "_absmean"] = np.abs(sig).mean(axis=1)
    diff = np.diff(sig, axis=1)
    d[prefix + "_mad"] = np.abs(diff).mean(axis=1)
    d[prefix + "_rms_diff"] = np.sqrt((diff ** 2).mean(axis=1))
    d[prefix + "_slope"] = _slope(sig, fs)
    return d


LAG_LO, LAG_HI = 18, 107
AC_RATES = (50, 70, 90, 120, 160)


def bvp_quality(bp, fs=FS_BVP):
    xz = bp - bp.mean(axis=1, keepdims=True)
    var = (xz ** 2).mean(axis=1) + 1e-9
    L = xz.shape[1]
    lags = np.arange(LAG_LO, LAG_HI)
    ac = np.empty((bp.shape[0], lags.size))
    for j, lag in enumerate(lags):
        ac[:, j] = (xz[:, :L - lag] * xz[:, lag:]).mean(axis=1)
    ac /= var[:, None]
    env = _movavg(np.abs(bp), 32)                  
    out = {
        "bvp_ac_peak": ac.max(axis=1), "bvp_ac_mean": ac.mean(axis=1),
        "bvpenv_mean": env.mean(axis=1), "bvpenv_std": env.std(axis=1),
        "bvpenv_min": env.min(axis=1), "bvpenv_max": env.max(axis=1),
        "bvpenv_slope": _slope(env, fs),
    }
    for bpm in AC_RATES:                                
        lag = int(round(60.0 * fs / bpm))               
        out["bvp_ac_%dbpm" % bpm] = ac[:, lag - LAG_LO]
    return out


def zero_crossings(bvp_bp, mag_bp):
    def _zcr(x, fs):
        s = np.sign(x)
        s[s == 0] = 1.0                                 
        return (np.diff(s, axis=1) != 0).sum(axis=1) * fs / x.shape[1]
    return {
        "bvp_zcr": _zcr(bvp_bp, FS_BVP),                       
        "accmag_zcr": _zcr(mag_bp, FS_ACC),                    
        "bvpdiff_zcr": _zcr(np.diff(bvp_bp, axis=1), FS_BVP),  
    }


def build_features(X):
    acc_x, acc_y, acc_z, bvp, eda = split_signals(X)
    mag = np.sqrt(acc_x ** 2 + acc_y ** 2 + acc_z ** 2)

    bvp_bp = _bandpass(bvp, 16, 107)
    mag_bp = _bandpass(mag, 8, 64)

    feats = {}
    feats.update(basic_stats(bvp, "bvp", FS_BVP))
    feats.update(bvp_quality(bvp_bp))
    feats.update(zero_crossings(bvp_bp, mag_bp))
    feats.update(basic_stats(acc_x, "accx", FS_ACC))
    feats.update(basic_stats(acc_y, "accy", FS_ACC))
    feats.update(basic_stats(acc_z, "accz", FS_ACC))
    feats.update(basic_stats(mag, "accmag", FS_ACC))
    feats.update(basic_stats(eda, "eda", FS_EDA))
    feats["acc_xy_corr"] = _row_corr(acc_x, acc_y)
    feats["acc_xz_corr"] = _row_corr(acc_x, acc_z)
    feats["acc_yz_corr"] = _row_corr(acc_y, acc_z)

    names = list(feats.keys())
    F = np.column_stack([feats[k] for k in names]).astype(np.float64)
    F[~np.isfinite(F)] = np.nan                       
    return F, names

def _expand(Z, degree, clip):
    Z = np.clip(Z, -clip, clip)
    return np.hstack([Z ** k for k in range(1, degree + 1)])


def fit_ridge_cv(F, y, lambdas, clips=(1.0,1.5, 2.0, 2.5, 3.0, 4.0),
                 degree=3, n_folds=5, metric="nmae", seed=0):
    med = np.nanmedian(F, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Fi = np.where(np.isfinite(F), F, med)
    mu = Fi.mean(axis=0)
    sd = Fi.std(axis=0)
    sd[sd == 0] = 1.0

    Zs = (Fi - mu) / sd
    n = Zs.shape[0]
    folds = np.array_split(np.random.default_rng(seed).permutation(n), n_folds)

    best = None                                       
    for clip in clips:
        Z = _expand(Zs, degree, clip)
        k = Z.shape[1]
        Xa = np.hstack([np.ones((n, 1)), Z])
        R = np.eye(k + 1)
        R[0, 0] = 0.0
        G = Xa.T @ Xa                                   
        Xty = Xa.T @ y
        pre = [(G - Xa[fk].T @ Xa[fk], Xty - Xa[fk].T @ y[fk], Xa[fk], y[fk])
               for fk in folds]
        for lam in lambdas:
            errs = []
            for A, b, Xk, yk in pre:
                W = np.linalg.inv(A + lam * R) @ b
                pr = Xk @ W
                c = yk - yk.mean()
                err = (np.abs(yk - pr).sum() / np.abs(c).sum()) if metric == "nmae" \
                      else (((yk - pr) ** 2).sum() / (c ** 2).sum())
                errs.append(err)
            cv = float(np.mean(errs))
            if best is None or cv < best[0]:        
                best = (cv, lam, clip, np.linalg.inv(G + lam * R) @ Xty)

    return {"med": med, "mu": mu, "sd": sd, "degree": degree,
            "W": best[3], "lambda": best[1], "clip": best[2], "cv": best[0]}


def predict(state, F):
    Fi = np.where(np.isfinite(F), F, state["med"])
    Z = _expand((Fi - state["mu"]) / state["sd"], state["degree"], state["clip"])
    return np.hstack([np.ones((F.shape[0], 1)), Z]) @ state["W"]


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
