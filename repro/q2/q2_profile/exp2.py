import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""P2 variant experiments: unified depth-parameterized model, isotonic post, t5 two-stage."""
import pandas as pd, numpy as np, lightgbm as lgb, warnings, sys
warnings.filterwarnings("ignore")
P = _W + "/"
TGT = [2, 3, 4]
ND = {1: 4.19, 2: 7.04, 3: 9.44, 4: 14.74, 5: 19.59, 6: 30.68, 7: 39.45, 8: 49.35}
GAP = ("2025-09-01", "2025-10-31 23:50")
REFN = ["lin", "pch", "quad", "above", "below", "dab", "dbe"]
A = pd.read_parquet(P + "wide_A.parquet")
B = pd.read_parquet(P + "wide_B.parquet")
BAD = {f"{p}{l}" for p in ("t", "s", "d") for l in TGT}
PERL = {f"{n}{l}" for n in REFN for l in TGT}
COMMON = [c for c in A.columns if c not in BAD and c not in PERL]
BLOCKS = {"A24": ("2024-09-01", "2024-10-14"), "B24": ("2024-10-14", "2024-10-31 23:50"),
          "A25": ("2025-07-15", "2025-08-31 23:50"), "B25": ("2025-11-01", "2025-11-30 23:50")}
PAR = dict(objective="l2", learning_rate=0.04, num_leaves=63, min_data_in_leaf=40,
           feature_fraction=0.45, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
           verbose=-1, num_threads=2, seed=0)


def stack(X, rows, layers=TGT):
    """long format: one row per (time, target layer)"""
    parts = []
    for L in layers:
        d = X.loc[rows, COMMON].copy()
        for n in REFN:
            d[n] = X.loc[rows, f"{n}{L}"]
        d["tdep"] = ND[L]
        d["lay"] = L
        d["y"] = A.loc[rows, f"t{L}"]
        d["idx"] = np.arange(rows.sum())
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


FEA_U = COMMON + REFN + ["tdep"]


def iso_post(pred, above, below, tol=0.0):
    """clamp into bracket then enforce monotone order in depth (PAVA, weights equal)"""
    p = np.clip(pred, np.minimum(above, below)[:, None] - tol, np.maximum(above, below)[:, None] + tol)
    dec = above >= below
    out = p.copy()
    for i in range(len(p)):
        v = p[i] if dec[i] else -p[i]
        # PAVA for non-increasing sequence
        s = list(v); w = [1.0] * len(v)
        j = 0
        while j < len(s) - 1:
            if s[j] < s[j + 1] - 1e-12:
                nv = (s[j] * w[j] + s[j + 1] * w[j + 1]) / (w[j] + w[j + 1])
                s[j] = nv; w[j] += w[j + 1]
                del s[j + 1]; del w[j + 1]
                if j > 0:
                    j -= 1
            else:
                j += 1
        rec = []
        for vv, ww in zip(s, w):
            rec += [vv] * int(ww)
        out[i] = np.array(rec) if dec[i] else -np.array(rec)
    return out


def evaluate(mode, unified, iso, par=None, nr=600, weight_season=0.0, huber=False):
    X = A if mode == "A" else B
    par = dict(PAR if par is None else par)
    if huber:
        par["objective"] = "huber"; par["alpha"] = 1.0
    res = {}
    for bn, (b0, b1) in BLOCKS.items():
        if (mode == "A") != bn.startswith("A"):
            continue
        b0, b1 = pd.Timestamp(b0), pd.Timestamp(b1)
        va = (X.index >= b0) & (X.index <= b1)
        buf = (X.index >= b0 - pd.Timedelta("3D")) & (X.index <= b1 + pd.Timedelta("3D"))
        gapm = (X.index >= GAP[0]) & (X.index <= GAP[1])
        base_ok = A[[f"t{L}" for L in TGT]].notna().all(axis=1) & X[[f"pch{L}" for L in TGT]].notna().all(axis=1)
        if mode == "A":
            base_ok &= A.t5.notna()
        tr = base_ok & ~buf & ~gapm
        vm = base_ok & va
        if vm.sum() < 100:
            continue
        yv = A.loc[vm, [f"t{L}" for L in TGT]].to_numpy()
        refv = X.loc[vm, [f"pch{L}" for L in TGT]].to_numpy()
        if unified:
            S = stack(X, tr)
            w = None
            if weight_season > 0:
                doy = S["doy"].to_numpy()
                dd = np.minimum(np.abs(doy - 274), 365.25 - np.abs(doy - 274))
                w = np.exp(-(dd / 60.0) ** 2 * weight_season)
            ds = lgb.Dataset(S[FEA_U], S.y - S.pch, weight=w)
            m = lgb.train(par, ds, num_boost_round=nr)
            V = stack(X, vm)
            pv = (m.predict(V[FEA_U]) + V.pch).to_numpy().reshape(3, -1).T
        else:
            pv = np.empty_like(yv)
            for j, L in enumerate(TGT):
                cols = COMMON + [f"{n}{L}" for n in REFN]
                w = None
                if weight_season > 0:
                    doy = X.loc[tr, "doy"].to_numpy()
                    dd = np.minimum(np.abs(doy - 274), 365.25 - np.abs(doy - 274))
                    w = np.exp(-(dd / 60.0) ** 2 * weight_season)
                m = lgb.train(par, lgb.Dataset(X.loc[tr, cols], (A[f"t{L}"] - X[f"pch{L}"])[tr], weight=w),
                              num_boost_round=nr)
                pv[:, j] = m.predict(X.loc[vm, cols]) + X.loc[vm, f"pch{L}"]
        if iso:
            ab = X.loc[vm, "above2"].to_numpy(); be = X.loc[vm, "below4"].to_numpy()
            pv = iso_post(pv, ab, be)
        rmse = np.sqrt(((pv - yv) ** 2).mean())
        per = np.sqrt(((pv - yv) ** 2).mean(0))
        ref = np.sqrt(((refv - yv) ** 2).mean())
        res[bn] = (rmse, ref, per, int(vm.sum()))
        print(f"  {bn}: {rmse:.4f} (ref {ref:.4f}) per-layer {np.round(per,4)} n={vm.sum()}", flush=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    variants = [
        ("sep", dict(unified=False, iso=False)),
        ("sep+iso", dict(unified=False, iso=True)),
        ("uni", dict(unified=True, iso=False)),
        ("uni+iso", dict(unified=True, iso=True)),
        ("uni+iso+seas", dict(unified=True, iso=True, weight_season=1.0)),
        ("uni+iso+huber", dict(unified=True, iso=True, huber=True)),
    ]
    for nm, kw in variants:
        if which != "all" and which != nm:
            continue
        for mode in ["A", "B"]:
            print(f"== {nm} mode {mode}", flush=True)
            evaluate(mode, **kw)
