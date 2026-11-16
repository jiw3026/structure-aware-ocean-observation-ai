import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, warnings, argparse
warnings.filterwarnings("ignore")
LEADS = [3, 6, 9, 12, 18, 24]

ap = argparse.ArgumentParser()
ap.add_argument("--smooth", type=int, default=0)
ap.add_argument("--logratio", type=int, default=0)
ap.add_argument("--wmin", type=float, default=1.0)   # min hs0 to include
ap.add_argument("--wlow", type=float, default=1.0)   # weight for hs0<1.5 rows
ap.add_argument("--leaves", type=int, default=31)
ap.add_argument("--lr", type=float, default=0.03)
ap.add_argument("--ff", type=float, default=0.5)
ap.add_argument("--minleaf", type=int, default=60)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--tag", default="base")
a = ap.parse_args()

ds = pd.read_parquet(_W + "/train_ds.parquet")
ds["t0"] = pd.to_datetime(ds.t0, utc=True)
ds["station"] = pd.Categorical(ds.station, categories=["G-ORS", "I-ORS", "S-ORS"]).codes
for c in ds.columns:
    if ds[c].dtype == bool:
        ds[c] = ds[c].astype(int)
drop = ["t0", "hs0", "fold"] + [f"y{L}" for L in LEADS] + [f"ys{L}" for L in LEADS]
FEATS = [c for c in ds.columns if c not in drop]

K = 6
edges = pd.date_range(ds.t0.min(), ds.t0.max(), periods=K + 1).tz_convert("UTC")
ds["fold"] = np.searchsorted(edges[1:-1], ds.t0, side="right")
PURGE = pd.Timedelta("78h")
EVAL = (ds.hs0 >= 1.5).to_numpy()
INC = (ds.hs0 >= a.wmin).to_numpy()
W = np.where(ds.hs0.to_numpy() >= 1.5, 1.0, a.wlow)

hs0 = ds.hs0.to_numpy()
oof = {}
iters = {}
res = []
for L in LEADS:
    ytrue = ds[f"y{L}"].to_numpy()
    lab = ds[f"ys{L}"].to_numpy() if a.smooth else ytrue
    z = np.log(np.maximum(lab, 0.05) / hs0) if a.logratio else lab - hs0
    pred = np.full(len(ds), np.nan)
    its = []
    for k in range(K):
        va = (ds.fold == k).to_numpy()
        lo, hi = ds.t0[va].min() - PURGE, ds.t0[va].max() + PURGE
        tr = (~va) & ((ds.t0 < lo) | (ds.t0 > hi)).to_numpy() & INC
        vv = va & EVAL
        ps = np.zeros(va.sum())
        for s in range(a.seeds):
            params = dict(objective="l2", learning_rate=a.lr, num_leaves=a.leaves,
                          min_data_in_leaf=a.minleaf, feature_fraction=a.ff,
                          bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                          verbose=-1, num_threads=1, seed=s, bagging_seed=s + 7,
                          feature_fraction_seed=s + 13)
            m = lgb.train(params, lgb.Dataset(ds.loc[tr, FEATS], z[tr], weight=W[tr]),
                          num_boost_round=3000,
                          valid_sets=[lgb.Dataset(ds.loc[vv, FEATS], z[vv])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            ps += m.predict(ds.loc[va, FEATS], num_iteration=m.best_iteration) / a.seeds
            its.append(m.best_iteration)
        pred[va] = ps
    p = hs0 * np.exp(pred) if a.logratio else hs0 + pred
    p = np.clip(p, 0, 30)
    oof[L] = p
    iters[L] = int(np.mean(its))
    e = p[EVAL] - ytrue[EVAL]
    res.append(e)
    print(f"+{L:2d}h {np.sqrt((e**2).mean()):.4f}  bias {e.mean():+.4f}  iters {iters[L]}", flush=True)

allе = np.concatenate(res)
print(f"[{a.tag}] OVERALL {np.sqrt((allе**2).mean()):.6f}")
np.save(_W + f"/oof_{a.tag}.npy", np.array([oof[L] for L in LEADS]))
json.dump(iters, open(_W + f"/iters_{a.tag}.json", "w"))
