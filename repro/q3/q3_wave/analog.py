import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""Analog (kNN trajectory) forecaster: complementary inductive bias to GBM."""
import numpy as np, pandas as pd, warnings
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")
LEADS = [3, 6, 9, 12, 18, 24]
KN = 60

ds = pd.read_parquet(_W + "/train_ds.parquet")
ds["t0"] = pd.to_datetime(ds.t0, utc=True)
K = 6
edges = pd.date_range(ds.t0.min(), ds.t0.max(), periods=K + 1).tz_convert("UTC")
ds["fold"] = np.searchsorted(edges[1:-1], ds.t0, side="right")
PURGE = pd.Timedelta("78h")
EVAL = (ds.hs0 >= 1.5).to_numpy()
hs0 = ds.hs0.to_numpy()

DESC = ["hs_last", "hs_m3", "hs_m6", "hs_m12", "hs_m24", "hs_sl3", "hs_sl6", "hs_sl12",
        "wspd_m1", "wspd_m3", "wspd_m6", "wspd_m12", "wspd_sl6", "wspd_sl12",
        "tp_last", "caph_t6", "caph_t12", "align", "hs_gap", "wvdir_sin3", "wvdir_cos3",
        "wdir_sin3", "wdir_cos3"]
Z = ds[DESC].to_numpy(float)
Z = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
mu, sd = Z.mean(0), Z.std(0) + 1e-9
Z = (Z - mu) / sd
# emphasise present state and wind forcing
wts = np.array([2.0 if c in ("hs_last", "wspd_m3", "wspd_m1", "hs_m3") else 1.0 for c in DESC])
Z = Z * wts

# ratio targets (scale-free analogs)
R = np.stack([ds[f"ys{L}"].to_numpy() / hs0 for L in LEADS], 1)

oof = np.full((len(LEADS), len(ds)), np.nan)
for k in range(K):
    va = (ds.fold == k).to_numpy()
    lo, hi = ds.t0[va].min() - PURGE, ds.t0[va].max() + PURGE
    tr = (~va) & ((ds.t0 < lo) | (ds.t0 > hi)).to_numpy()
    nn = NearestNeighbors(n_neighbors=KN).fit(Z[tr])
    d, i = nn.kneighbors(Z[va])
    w = 1.0 / (d + 0.5)
    w /= w.sum(1, keepdims=True)
    Rtr = R[tr]
    for j, L in enumerate(LEADS):
        oof[j, va] = hs0[va] * (Rtr[:, j][i] * w).sum(1)

res = []
for j, L in enumerate(LEADS):
    e = np.clip(oof[j], 0, 30)[EVAL] - ds[f"y{L}"].to_numpy()[EVAL]
    res.append(e)
    print(f"+{L:2d}h {np.sqrt((e**2).mean()):.4f}", flush=True)
print(f"[analog] OVERALL {np.sqrt((np.concatenate(res)**2).mean()):.6f}")
np.save(_W + "/oof_analog.npy", np.clip(oof, 0, 30))
np.save(_W + "/analog_norm.npy", np.stack([mu, sd, wts]))
