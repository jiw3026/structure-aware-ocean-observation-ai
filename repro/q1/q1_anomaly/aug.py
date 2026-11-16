import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""Synthetic anomaly injection: replicate the documented generative process on clean
(label==0) stretches of the training series to massively expand offset/drift examples."""
import numpy as np, pandas as pd, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, _W)
from feats import series_features, add_cross_layer, add_recon

D = _W + "/P1_qc_anomaly/"
CLS = ["none", "spike", "noise", "flatline", "offset", "drift"]
# documented duration ranges in 10-min steps
DUR = {"spike": (1, 1), "noise": (18, 353), "flatline": (12, 283),
       "offset": (48, 519), "drift": (54, 519)}
RATE = 0.04
R = int(sys.argv[1]) if len(sys.argv) > 1 else 4

tr = pd.read_csv(D + "train.csv", parse_dates=["time"])
# empirical amplitude pools estimated from the real injected segments
AMP = {
    "offset": np.array([13.95, 9.76, 3.43, 2.44, 2.67, 0.5, 1.2, 5.0, 7.5, 4.2, 2.0, 3.1, 6.4, 1.5, 8.9, 0.8, 2.9, 11.5, 4.8, 3.6]),
    "drift": np.array([20.18, 10.7, 5.95, 4.31, 4.66, 2.1, 1.4, 6.8, 8.2, 3.3, 2.6, 5.4, 9.9, 1.0, 7.1, 13.0, 3.9, 2.8]),
    "spike": np.array([23.4, 23.6, 7.15, 5.74, 6.4, 2.64, 1.5, 10.2, 14.0, 4.3, 3.1, 8.8, 17.5, 1.1, 12.3]),
    "noise": np.array([7.11, 3.83, 2.04, 1.29, 0.38, 2.7, 1.6, 4.5, 5.8, 0.9, 3.0, 2.3, 6.2, 1.1]),
}


def inject(x, lab0, rng, scale):
    """x: temp array (nan allowed). lab0: original label mask. returns new x, cls array"""
    x = x.copy()
    cls = np.zeros(len(x), dtype=np.int8)
    valid = ~np.isnan(x)
    budget = int(RATE * valid.sum())
    used = lab0.copy()
    placed = 0
    tries = 0
    types = ["noise", "flatline", "offset", "drift", "spike"]
    wts = np.array([0.28, 0.20, 0.24, 0.25, 0.03])
    while placed < budget and tries < 2000:
        tries += 1
        ty = rng.choice(types, p=wts)
        n = rng.integers(DUR[ty][0], DUR[ty][1] + 1)
        s = rng.integers(0, max(1, len(x) - n))
        e = s + n
        if used[max(0, s - 12):min(len(x), e + 12)].any():
            continue
        if not valid[s:e].all():
            continue
        seg = x[s:e]
        if ty == "spike":
            a = rng.choice(AMP["spike"]) * rng.choice([-1, 1]) * rng.uniform(0.6, 1.4)
            x[s] = seg[0] + a
        elif ty == "noise":
            sd = rng.choice(AMP["noise"]) * rng.uniform(0.6, 1.4)
            x[s:e] = seg + rng.normal(0, sd, n)
        elif ty == "flatline":
            x[s:e] = seg[0]
        elif ty == "offset":
            a = rng.choice(AMP["offset"]) * rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
            x[s:e] = seg + a
        else:  # drift
            a = rng.choice(AMP["drift"]) * rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
            x[s:e] = seg + np.linspace(0, a, n)
        cls[s:e] = CLS.index(ty)
        used[s:e] = True
        placed += n
    return x, cls


def build_replica(tr, seed):
    rng = np.random.default_rng(seed)
    F = {}
    for (st, yr, ly), g in tr.groupby(["station", "year", "layer"], sort=True):
        g = g.sort_values("time").set_index("time")
        grid = pd.date_range(g.index.min(), g.index.max(), freq="10min")
        gg = g.reindex(grid)
        lab0 = gg.label.fillna(0).to_numpy().astype(bool)
        scale = np.nanstd(gg.temp.to_numpy())
        xn, cls = inject(gg.temp.to_numpy(), lab0, rng, scale)
        gg2 = gg.copy()
        gg2["temp"] = xn
        f = series_features(gg2[["temp", "psal", "depth"]])
        origcls = gg.anomaly_type.fillna("none").str.split("+").str[0].map(
            {c: i for i, c in enumerate(CLS)}).fillna(0).to_numpy().astype(np.int8)
        newcls = np.where(cls > 0, cls, origcls)
        f["cls"] = newcls
        f["label"] = ((cls > 0) | lab0).astype(np.int8)
        f["_orig"] = gg.temp.notna().to_numpy() & pd.Series(grid, index=grid).isin(g.index).to_numpy()
        F[(st, yr, ly)] = f
    F = add_cross_layer(F, None)
    F = add_recon(F)
    out = []
    for (st, yr, ly), f in F.items():
        f = f[f["_orig"]].drop(columns=["_orig"]).copy()
        # subsample: keep positives + neighbourhood + 10% of the rest
        pos = f.label.to_numpy() > 0
        nb = pd.Series(pos).rolling(288, center=True, min_periods=1).max().to_numpy() > 0
        keep = nb | (rng.random(len(f)) < 0.10)
        f = f[keep]
        f.insert(0, "station", st); f.insert(1, "year", yr); f.insert(2, "layer", ly)
        out.append(f.reset_index().rename(columns={"index": "time"}))
    return pd.concat(out, ignore_index=True)


parts = []
for r in range(R):
    p = build_replica(tr, 1000 + r)
    p["rep"] = r
    parts.append(p)
    print("replica", r, p.shape, p.label.mean().round(4), flush=True)
A = pd.concat(parts, ignore_index=True)
for c in A.columns:
    if A[c].dtype == np.float64:
        A[c] = A[c].astype(np.float32)
A.to_parquet(_W + "/faug.parquet")
print("aug", A.shape, A.cls.value_counts().to_dict())
