import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np
from scipy.interpolate import PchipInterpolator

D = _W + "/P2_profile_restore/"
P = _W + "/"
LAY = [1, 2, 3, 4, 5, 6, 7, 8]
ND = {1: 4.19, 2: 7.04, 3: 9.44, 4: 14.74, 5: 19.59, 6: 30.68, 7: 39.45, 8: 49.35}
OPEN = [1, 5, 6, 7, 8]
TGT = [2, 3, 4]


def load():
    o = pd.read_csv(D + "observations.csv", parse_dates=["time"])
    o["time"] = o.time.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    W = pd.DataFrame(index=pd.date_range(o.time.min(), o.time.max(), freq="10min"))
    for v, pre in [("temp", "t"), ("psal", "s"), ("depth", "d")]:
        p = o.pivot_table(index="time", columns="layer", values=v)
        p.columns = [f"{pre}{c}" for c in p.columns]
        W = W.join(p)
    return W


def add_ref(W, open_layers, suffix=""):
    """reference profile estimates at target depths from the given open layers"""
    x = np.array([ND[l] for l in open_layers], float)
    Y = W[[f"t{l}" for l in open_layers]].to_numpy(float)
    av = ~np.isnan(Y)
    # tide offset proxy from actual depths of open layers
    dd = W[[f"d{l}" for l in open_layers]].to_numpy(float) - x[None, :]
    W["tide" + suffix] = np.nanmean(dd, axis=1)
    W["nopen" + suffix] = av.sum(1)
    pat = pd.Series([r.tobytes() for r in av])
    for L in TGT:
        for nm in ["lin", "pch", "quad", "above", "below", "dab", "dbe"]:
            W[f"{nm}{L}{suffix}"] = np.nan
    for _, idx in pd.Series(np.arange(len(W))).groupby(pat.values).groups.items():
        idx = np.asarray(idx)
        m = av[idx[0]]
        if m.sum() < 2:
            continue
        xs = x[m]
        Ys = Y[np.ix_(idx, m)]
        td = np.array([ND[L] for L in TGT], float)
        # linear (with clamped extrapolation)
        lin = np.empty((len(idx), 3))
        for j, t in enumerate(td):
            k = np.searchsorted(xs, t)
            if k == 0:
                lin[:, j] = Ys[:, 0]
            elif k >= len(xs):
                lin[:, j] = Ys[:, -1]
            else:
                w = (t - xs[k - 1]) / (xs[k] - xs[k - 1])
                lin[:, j] = Ys[:, k - 1] * (1 - w) + Ys[:, k] * w
        pch = PchipInterpolator(xs, Ys, axis=1, extrapolate=True)(td)
        for j, L in enumerate(TGT):
            W.iloc[idx, W.columns.get_loc(f"lin{L}{suffix}")] = lin[:, j]
            W.iloc[idx, W.columns.get_loc(f"pch{L}{suffix}")] = pch[:, j]
            t = td[j]
            k = np.searchsorted(xs, t)
            ai = max(k - 1, 0); bi = min(k, len(xs) - 1)
            W.iloc[idx, W.columns.get_loc(f"above{L}{suffix}")] = Ys[:, ai]
            W.iloc[idx, W.columns.get_loc(f"below{L}{suffix}")] = Ys[:, bi]
            W.iloc[idx, W.columns.get_loc(f"dab{L}{suffix}")] = t - xs[ai]
            W.iloc[idx, W.columns.get_loc(f"dbe{L}{suffix}")] = xs[bi] - t
            # quadratic through 3 nearest available layers
            o3 = np.argsort(np.abs(xs - t))[:3]
            if len(o3) >= 3:
                A = np.vstack([np.ones(3), xs[o3], xs[o3] ** 2]).T
                c = np.linalg.solve(A, Ys[:, o3].T)
                W.iloc[idx, W.columns.get_loc(f"quad{L}{suffix}")] = c[0] + c[1] * t + c[2] * t ** 2
            else:
                W.iloc[idx, W.columns.get_loc(f"quad{L}{suffix}")] = lin[:, j]
    return W


def add_time(W):
    t = W.index
    doy = t.dayofyear + t.hour / 24
    W["doy"] = doy
    W["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); W["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    h = t.hour + t.minute / 60
    W["h_sin"] = np.sin(2 * np.pi * h / 24); W["h_cos"] = np.cos(2 * np.pi * h / 24)
    hrs = (t - pd.Timestamp("2024-01-01")).total_seconds() / 3600
    for nm, per in [("m2", 12.4206), ("s2", 12.0), ("k1", 23.9345), ("o1", 25.8193), ("mf", 14.765 * 24)]:
        W[nm + "_sin"] = np.sin(2 * np.pi * hrs / per); W[nm + "_cos"] = np.cos(2 * np.pi * hrs / per)
    W["year25"] = (t.year == 2025).astype(int)
    return W


def add_dyn(W, cols=("t1", "t5", "t6", "t7", "t8", "s1", "s6")):
    for c in cols:
        v = W[c]
        for k in [3, 6, 18, 36, 72, 144, 432]:
            W[f"{c}_ma{k}"] = v.rolling(k, min_periods=max(2, k // 4), center=True).mean()
        for k in [18, 144]:
            W[f"{c}_sd{k}"] = v.rolling(k, min_periods=max(2, k // 4), center=True).std()
        for k in [-36, -6, -1, 1, 6, 36]:
            W[f"{c}_lag{k}"] = v.shift(k)
        W[f"{c}_d6"] = v - v.shift(6)
        W[f"{c}_d144"] = v - v.shift(144)
        W[f"{c}_dev"] = v - W[f"{c}_ma432"]
    return W


def add_struct(W):
    W["g15"] = (W.t1 - W.t5) / (ND[5] - ND[1])
    W["g16"] = (W.t1 - W.t6) / (ND[6] - ND[1])
    W["g56"] = (W.t5 - W.t6) / (ND[6] - ND[5])
    W["g67"] = (W.t6 - W.t7) / (ND[7] - ND[6])
    W["g78"] = (W.t7 - W.t8) / (ND[8] - ND[7])
    W["g18"] = (W.t1 - W.t8) / (ND[8] - ND[1])
    W["strat"] = W.t1 - W.t8
    W["curv_deep"] = W.g56 - W.g67
    W["sg15"] = W.s1 - W.s5
    W["sg16"] = W.s1 - W.s6
    W["sg18"] = W.s1 - W.s8
    for a, b in [(1, 5), (1, 6), (5, 6), (6, 7), (7, 8)]:
        W[f"r{a}{b}"] = (W[f"t{a}"] - W[f"t{b}"]) / (W.t1 - W.t8).replace(0, np.nan)
    return W


if __name__ == "__main__":
    W = load()
    W = add_time(W)
    W = add_dyn(W)
    W = add_struct(W)
    W = add_ref(W, OPEN)
    W.to_parquet(P + "wide.parquet")
    print(W.shape)
    gap = (W.index >= "2025-09-01") & (W.index <= "2025-10-31 23:50")
    print("gap ref nan:", W.loc[gap, ["lin2", "pch2", "quad2", "lin4", "pch4"]].isna().sum().to_dict())
    print(W.loc[gap, ["nopen", "tide"]].describe().round(3).to_string())
