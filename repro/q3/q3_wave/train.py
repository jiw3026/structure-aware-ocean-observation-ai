import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, pandas as pd, lightgbm as lgb, sys, json, warnings
warnings.filterwarnings("ignore")
LEADS = [3, 6, 9, 12, 18, 24]
ds = pd.read_parquet(_W + "/train_ds.parquet")
ds["t0"] = pd.to_datetime(ds.t0, utc=True)
ds["station"] = pd.Categorical(ds.station, categories=["G-ORS", "I-ORS", "S-ORS"]).codes
for c in ds.columns:
    if ds[c].dtype == bool:
        ds[c] = ds[c].astype(int)
drop = ["t0", "hs0"] + [f"y{L}" for L in LEADS]
FEATS = [c for c in ds.columns if c not in drop]

# time-block folds with purge (78h) around boundaries
tmin, tmax = ds.t0.min(), ds.t0.max()
K = 6
edges = pd.date_range(tmin, tmax, periods=K + 1)
fold = np.searchsorted(edges[1:-1].tz_convert("UTC"), ds.t0, side="right")
ds["fold"] = fold
PURGE = pd.Timedelta("78h")

params = dict(objective="l2", learning_rate=0.03, num_leaves=31, min_data_in_leaf=60,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=5.0, verbose=-1, num_threads=2, seed=0)

EVAL = ds.hs0 >= 1.5
oof = {L: np.full(len(ds), np.nan) for L in LEADS}
best_iters = {}
for L in LEADS:
    y = ds[f"y{L}"].to_numpy() - ds.hs0.to_numpy()
    its = []
    for k in range(K):
        va = (ds.fold == k).to_numpy()
        lo, hi = ds.t0[va].min() - PURGE, ds.t0[va].max() + PURGE
        tr = (~va) & ((ds.t0 < lo) | (ds.t0 > hi)).to_numpy()
        m = lgb.train(params, lgb.Dataset(ds.loc[tr, FEATS], y[tr]),
                      num_boost_round=3000,
                      valid_sets=[lgb.Dataset(ds.loc[va & EVAL, FEATS], y[va & EVAL])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[L][va] = m.predict(ds.loc[va, FEATS], num_iteration=m.best_iteration)
        its.append(m.best_iteration)
    best_iters[L] = int(np.mean(its))
    p = np.clip(ds.hs0.to_numpy() + oof[L], 0, 30)
    e = p[EVAL] - ds[f"y{L}"].to_numpy()[EVAL]
    pe = ds.hs0.to_numpy()[EVAL] - ds[f"y{L}"].to_numpy()[EVAL]
    print(f"+{L:2d}h  model {np.sqrt((e**2).mean()):.4f}   persist {np.sqrt((pe**2).mean()):.4f}  iters {best_iters[L]}", flush=True)

allm = np.concatenate([np.clip(ds.hs0.to_numpy() + oof[L], 0, 30)[EVAL] - ds[f"y{L}"].to_numpy()[EVAL] for L in LEADS])
allp = np.concatenate([(ds.hs0.to_numpy() - ds[f"y{L}"].to_numpy())[EVAL] for L in LEADS])
print(f"OVERALL model {np.sqrt((allm**2).mean()):.6f}  persist {np.sqrt((allp**2).mean()):.6f}  n={EVAL.sum()}")
json.dump(best_iters, open(_W + "/iters.json", "w"))
np.save(_W + "/oof.npy", np.array([oof[L] for L in LEADS]))
