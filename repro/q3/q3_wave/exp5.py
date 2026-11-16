import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""Q3 round 2: add diverse base learners (huber LGBM, sklearn HGB, ridge) for the blend."""
import numpy as np, pandas as pd, lightgbm as lgb, json, warnings, sys
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
LEADS = [3, 6, 9, 12, 18, 24]
P3 = _W + "/"
ds = pd.read_parquet(P3 + "train_ds.parquet")
ds["t0"] = pd.to_datetime(ds.t0, utc=True)
ds["station"] = pd.Categorical(ds.station, categories=["G-ORS", "I-ORS", "S-ORS"]).codes
for c in ds.columns:
    if ds[c].dtype == bool:
        ds[c] = ds[c].astype(int)
drop = ["t0", "hs0", "fold", "case_id"] + [f"y{L}" for L in LEADS] + [f"ys{L}" for L in LEADS]
FEATS = [c for c in ds.columns if c not in drop]
K = 6
edges = pd.date_range(ds.t0.min(), ds.t0.max(), periods=K + 1).tz_convert("UTC")
ds["fold"] = np.searchsorted(edges[1:-1], ds.t0, side="right")
PURGE = pd.Timedelta("78h")
EVAL = (ds.hs0 >= 1.5).to_numpy()
hs0 = ds.hs0.to_numpy()
W = np.where(hs0 >= 1.5, 1.0, 0.5)
Xall = ds[FEATS].to_numpy(np.float32)
med = np.nanmedian(Xall, axis=0)
Xf = np.where(np.isnan(Xall), med, Xall)
sc = StandardScaler().fit(Xf)
Xs = sc.transform(Xf)
MODEL = sys.argv[1]


def fit_one(tr, va, z, L):
    if MODEL == "G_huber":
        par = dict(objective="huber", alpha=0.5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=60,
                   feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                   verbose=-1, num_threads=2, seed=0, bagging_seed=7, feature_fraction_seed=13)
        m = lgb.train(par, lgb.Dataset(ds.loc[tr, FEATS], z[tr], weight=W[tr]), num_boost_round=900)
        return m.predict(ds.loc[va, FEATS])
    if MODEL == "H_hgb":
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=100, l2_regularization=1.0,
                                          max_features=0.3, random_state=0, early_stopping=False)
        m.fit(Xall[tr], z[tr], sample_weight=W[tr])
        return m.predict(Xall[va])
    if MODEL == "I_ridge":
        m = Ridge(alpha=50.0).fit(Xs[tr], z[tr], sample_weight=W[tr])
        return m.predict(Xs[va])
    raise SystemExit("unknown model")


oof = {}
res = []
for L in LEADS:
    ytrue = ds[f"y{L}"].to_numpy()
    z = ds[f"ys{L}"].to_numpy() - hs0
    pred = np.full(len(ds), np.nan)
    for k in range(K):
        va = (ds.fold == k).to_numpy()
        lo, hi = ds.t0[va].min() - PURGE, ds.t0[va].max() + PURGE
        tr = (~va) & ((ds.t0 < lo) | (ds.t0 > hi)).to_numpy()
        pred[va] = fit_one(tr, va, z, L)
    p = np.clip(hs0 + pred, 0, 30)
    oof[L] = p
    e = p[EVAL] - ytrue[EVAL]
    res.append(e)
    print(f"+{L:2d}h {np.sqrt((e**2).mean()):.4f} bias {e.mean():+.4f}", flush=True)
print(f"[{MODEL}] OVERALL {np.sqrt((np.concatenate(res)**2).mean()):.6f}")
np.save(P3 + f"oof_{MODEL}.npy", np.array([oof[L] for L in LEADS]))
