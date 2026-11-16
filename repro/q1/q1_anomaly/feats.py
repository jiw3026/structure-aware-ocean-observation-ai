"""P1 feature engineering: per (station,year,layer) series on a regular 10-min grid."""
import numpy as np
import pandas as pd

STEP = "10min"
W = {"1h": 6, "3h": 18, "6h": 36, "12h": 72, "24h": 144, "3d": 432, "7d": 1008}


def _cmed(s, w):
    return s.rolling(w, center=True, min_periods=max(3, w // 4)).median()


def _cstd(s, w):
    return s.rolling(w, center=True, min_periods=max(3, w // 4)).std()


def _cmean(s, w):
    return s.rolling(w, center=True, min_periods=max(3, w // 4)).mean()


def _runlen_eq(x):
    """backward run length of consecutive (near) equal values"""
    eq = (np.abs(np.diff(x, prepend=np.nan)) < 1e-9)
    out = np.zeros(len(x))
    c = 0
    for i in range(len(x)):
        c = c + 1 if eq[i] else 0
        out[i] = c
    return out


def series_features(g):
    """g: DataFrame indexed by a regular 10-min DatetimeIndex, cols temp/psal/depth"""
    f = pd.DataFrame(index=g.index)
    x, p, d = g.temp, g.psal, g.depth

    # ---- differences
    for k in [1, 2, 3, 6, 18, 36, 72, 144]:
        f[f"dp{k}"] = x.diff(k)
        f[f"dn{k}"] = -x.diff(-k)
    d1 = f["dp1"]
    mad1 = d1.abs().rolling(W["7d"], center=True, min_periods=50).median()
    f["mad1"] = mad1
    f["z_d1"] = d1.abs() / (mad1 + 1e-4)
    f["z_d1_next"] = f["dn1"].abs() / (mad1 + 1e-4)
    f["spike_shape"] = (f["dp1"] * f["dn1"]) / (mad1**2 + 1e-6)   # negative & large => spike
    f["z_d6"] = f["dp6"].abs() / (mad1 * 2.45 + 1e-4)

    # ---- flatline
    rl = _runlen_eq(x.to_numpy())
    f["rep_back"] = rl
    f["rep_fwd"] = _runlen_eq(x.to_numpy()[::-1])[::-1]
    f["rep_len"] = f.rep_back + f.rep_fwd - 1
    eqf = (d1.abs() < 1e-9).astype(float)
    for w in [12, 36, 72]:
        f[f"eqfrac{w}"] = eqf.rolling(w, center=True, min_periods=4).mean()

    # ---- variance / noise
    for nm in ["1h", "3h", "6h", "12h"]:
        w = W[nm]
        s = _cstd(x, w)
        f[f"std_{nm}"] = s
        base = s.rolling(W["7d"], center=True, min_periods=50).median()
        f[f"stdr_{nm}"] = s / (base + 1e-4)
        sd = _cstd(d1, w)
        f[f"sdd_{nm}"] = sd / (sd.rolling(W["7d"], center=True, min_periods=50).median() + 1e-4)
    # roughness: |d1| vs |d6|/sqrt(6)  (white noise vs smooth signal)
    f["rough"] = d1.abs().rolling(W["3h"], center=True, min_periods=4).median() / (
        f["dp6"].abs().rolling(W["3h"], center=True, min_periods=4).median() / 2.45 + 1e-4)

    # ---- baselines / offset & drift
    scale = _cstd(x, W["7d"]) + 1e-3
    f["scale7d"] = scale
    for nm in ["1h", "6h", "12h", "24h", "3d", "7d"]:
        m = _cmed(x, W[nm])
        f[f"dev_{nm}"] = x - m
        f[f"zdev_{nm}"] = (x - m) / scale
    # centered 7d median excluding +-12h around t (robust "outside" reference)
    long_sum = x.rolling(W["7d"], center=True, min_periods=100).mean()
    near_sum = x.rolling(W["24h"], center=True, min_periods=20).mean()
    nl = x.rolling(W["7d"], center=True, min_periods=100).count()
    nn = x.rolling(W["24h"], center=True, min_periods=20).count()
    out_mean = (long_sum * nl - near_sum * nn) / (nl - nn).replace(0, np.nan)
    f["dev_out"] = x - out_mean
    f["zdev_out"] = f["dev_out"] / scale
    f["dev_out_m12h"] = _cmean(f["dev_out"], W["12h"])
    f["dev_out_m24h"] = _cmean(f["dev_out"], W["24h"])
    f["zdev_out_m12h"] = f["dev_out_m12h"] / scale

    # ---- step (matched filter) & slope
    for nm in ["1h", "3h", "6h", "12h"]:
        w = W[nm]
        pre = x.shift(1).rolling(w, min_periods=max(3, w // 4)).mean()
        post = x.shift(-1)[::-1].rolling(w, min_periods=max(3, w // 4)).mean()[::-1]
        f[f"step_{nm}"] = post - pre
        f[f"zstep_{nm}"] = (post - pre) / scale
    for nm in ["6h", "12h", "24h"]:
        w = W[nm]
        t = np.arange(len(x)) / 6.0
        cov = x.rolling(w, center=True, min_periods=w // 3).cov(pd.Series(t, index=x.index))
        var = pd.Series(t, index=x.index).rolling(w, center=True, min_periods=w // 3).var()
        f[f"slope_{nm}"] = cov / var
        f[f"zslope_{nm}"] = f[f"slope_{nm}"] / scale

    # ---- psal consistency (psal is never corrupted)
    for nm in ["3h", "12h", "24h", "3d"]:
        f[f"pdev_{nm}"] = p - _cmed(p, W[nm])
    pscale = _cstd(p, W["7d"]) + 1e-4
    f["pscale"] = pscale
    f["zpdev_out"] = (p - (p.rolling(W["7d"], center=True, min_periods=100).mean())) / pscale
    f["pstdr_3h"] = _cstd(p, W["3h"]) / (_cstd(p, W["3h"]).rolling(W["7d"], center=True, min_periods=50).median() + 1e-4)
    dp1 = p.diff()
    w = W["3h"]
    f["corr_tp_3h"] = d1.rolling(w, center=True, min_periods=8).corr(dp1)
    f["corr_tp_12h"] = d1.rolling(W["12h"], center=True, min_periods=20).corr(dp1)
    # local T-S regression residual (7d window)
    wl = W["7d"]
    cov = x.rolling(wl, center=True, min_periods=100).cov(p)
    var = p.rolling(wl, center=True, min_periods=100).var()
    beta = cov / (var + 1e-6)
    f["ts_beta"] = beta
    f["ts_resid"] = (x - _cmean(x, wl)) - beta * (p - _cmean(p, wl))
    f["ts_resid_z"] = f["ts_resid"] / (_cstd(f["ts_resid"], wl) + 1e-3)
    f["ts_resid_m12h"] = _cmean(f["ts_resid"], W["12h"])
    f["ts_resid_z12h"] = f["ts_resid_m12h"] / (_cstd(f["ts_resid"], wl) + 1e-3)
    # temp-only dev not explained by psal dev
    f["dev_minus_pdev"] = f["zdev_out"] - f["zpdev_out"]

    # ---- depth
    f["depth_d1"] = d.diff()
    f["depth_std_3h"] = _cstd(d, W["3h"])
    f["depth_dev_24h"] = d - _cmed(d, W["24h"])
    f["depth_dev_3d"] = d - _cmed(d, W["3d"])

    # ---- calendar / context
    f["month"] = g.index.month
    f["doy"] = g.index.dayofyear
    f["hour"] = g.index.hour + g.index.minute / 60
    f["temp"] = x
    f["psal"] = p
    f["valid"] = x.notna().astype(int)
    return f


def add_cross_layer(F, meta):
    """F: dict (station,year,layer) -> feature frame. Adds cross-layer coherence features."""
    from collections import defaultdict
    by_st = defaultdict(list)
    for (st, yr, ly) in F:
        by_st[(st, yr)].append(ly)
    for (st, yr), lys in by_st.items():
        if len(lys) < 2:
            for ly in lys:
                for c in ["xl_n", "xl_dev", "xl_zdev", "xl_dev12h", "xl_raw", "xl_rank"]:
                    F[(st, yr, ly)][c] = np.nan
                F[(st, yr, ly)]["xl_n"] = 0
            continue
        idx = None
        for ly in lys:
            idx = F[(st, yr, ly)].index if idx is None else idx.union(F[(st, yr, ly)].index)
        DEV = pd.DataFrame({ly: F[(st, yr, ly)]["dev_out"].reindex(idx) for ly in lys})
        RAW = pd.DataFrame({ly: F[(st, yr, ly)]["temp"].reindex(idx) for ly in lys})
        for ly in lys:
            others = [c for c in lys if c != ly]
            omed = DEV[others].median(axis=1)
            on = DEV[others].notna().sum(axis=1)
            f = F[(st, yr, ly)]
            f["xl_n"] = on.reindex(f.index)
            f["xl_dev"] = (DEV[ly] - omed).reindex(f.index)
            f["xl_zdev"] = (f["xl_dev"] / f["scale7d"])
            f["xl_dev12h"] = f["xl_dev"].rolling(W["12h"], center=True, min_periods=20).mean()
            rawdiff = (RAW[ly] - RAW[others].median(axis=1))
            f["xl_raw"] = (rawdiff - rawdiff.rolling(W["3d"], center=True, min_periods=50).median()).reindex(f.index)
            f["xl_rank"] = RAW.rank(axis=1, pct=True)[ly].reindex(f.index)
    return F


def build(df, with_label=True):
    out = []
    F = {}
    for (st, yr, ly), g in df.groupby(["station", "year", "layer"], sort=True):
        g = g.sort_values("time").set_index("time")
        grid = pd.date_range(g.index.min(), g.index.max(), freq=STEP)
        gg = g.reindex(grid)
        F[(st, yr, ly)] = series_features(gg[["temp", "psal", "depth"]])
        F[(st, yr, ly)]["_orig"] = gg.temp.notna() & pd.Series(grid, index=grid).isin(g.index)
        if with_label:
            F[(st, yr, ly)]["label"] = gg.label
            F[(st, yr, ly)]["atype"] = gg.anomaly_type.fillna("none").where(gg.temp.notna())
    F = add_cross_layer(F, None)
    F = add_recon(F)
    for (st, yr, ly), f in F.items():
        f = f[f["_orig"]].drop(columns=["_orig"]).copy()
        f.insert(0, "station", st)
        f.insert(1, "year", yr)
        f.insert(2, "layer", ly)
        f = f.reset_index().rename(columns={"index": "time"})
        out.append(f)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- reconstruction
def _trimmed_ols(X, y, trim=0.10, iters=3):
    keep = np.ones(len(y), bool)
    b = None
    for _ in range(iters):
        Xk, yk = X[keep], y[keep]
        if len(yk) < 50:
            break
        b, *_ = np.linalg.lstsq(Xk, yk, rcond=None)
        r = y - X @ b
        thr = np.quantile(np.abs(r[keep]), 1 - trim)
        keep = np.abs(r) <= max(thr, 1e-6)
    if b is None:
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def add_recon(F):
    """Unsupervised reconstruction of temp from psal + other layers + seasonal harmonics,
    fitted per series with trimmed least squares (labels never used)."""
    from collections import defaultdict
    by_st = defaultdict(list)
    for (st, yr, ly) in F:
        by_st[(st, yr)].append(ly)
    for (st, yr), lys in by_st.items():
        idx = None
        for ly in lys:
            idx = F[(st, yr, ly)].index if idx is None else idx.union(F[(st, yr, ly)].index)
        RAW = pd.DataFrame({ly: F[(st, yr, ly)]["temp"].reindex(idx) for ly in lys})
        for ly in lys:
            f = F[(st, yr, ly)]
            others = [c for c in lys if c != ly]
            om = RAW[others].median(axis=1).reindex(f.index) if others else None
            doy = f.index.dayofyear.to_numpy() / 365.25
            hr = (f.index.hour.to_numpy() + f.index.minute.to_numpy() / 60) / 24
            tl = np.arange(len(f)) / len(f)
            cols = [np.ones(len(f)), np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy),
                    np.sin(4 * np.pi * doy), np.cos(4 * np.pi * doy),
                    np.sin(2 * np.pi * hr), np.cos(2 * np.pi * hr), tl,
                    f["psal"].to_numpy()]
            if others:
                cols.append(om.to_numpy())
            X = np.column_stack(cols)
            yv = f["temp"].to_numpy()
            ok = np.isfinite(X).all(1) & np.isfinite(yv)
            r = np.full(len(f), np.nan)
            if ok.sum() > 200:
                b = _trimmed_ols(X[ok], yv[ok])
                r[ok] = yv[ok] - X[ok] @ b
            rs = pd.Series(r, index=f.index)
            sig = rs.rolling(W["7d"], center=True, min_periods=100).std()
            f["rec_r"] = rs
            f["rec_z"] = rs / (sig + 1e-3)
            for nm in ["1h", "12h", "24h", "3d"]:
                m = rs.rolling(W[nm], center=True, min_periods=max(3, W[nm] // 4)).mean()
                f[f"rec_m{nm}"] = m
                f[f"rec_zm{nm}"] = m / (sig + 1e-3)
            pre = rs.shift(1).rolling(W["12h"], min_periods=12).mean()
            post = rs.shift(-1)[::-1].rolling(W["12h"], min_periods=12).mean()[::-1]
            f["rec_step12h"] = (post - pre) / (sig + 1e-3)
            t6 = pd.Series(np.arange(len(f)) / 6.0, index=f.index)
            w = W["24h"]
            f["rec_slope24h"] = (rs.rolling(w, center=True, min_periods=w // 3).cov(t6) /
                                 t6.rolling(w, center=True, min_periods=w // 3).var()) / (sig + 1e-3)
            f["rec_absz_m12h"] = rs.abs().rolling(W["12h"], center=True, min_periods=18).mean() / (sig + 1e-3)
    return F
