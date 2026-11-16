import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""train2.py with identical semantics but ~3x lower peak memory.

Differences from train2.py are purely mechanical: feature matrices are assembled as
float32 numpy arrays (no pandas concat copies) and the augmented frame is loaded once
as float32 and freed from raw form after Dataset construction.  Row order, weights,
parameters and seeds are unchanged, so LightGBM produces the same boosters.
"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings, json, sys, gc, os
warnings.filterwarnings("ignore")
P = _W + "/"
AUG = sys.argv[1] if len(sys.argv) > 1 else "faug.parquet"
OUT = sys.argv[2] if len(sys.argv) > 2 else "oof_proba2.npy"
CLS = ["none", "spike", "noise", "flatline", "offset", "drift"]
F = pd.read_parquet(P + "ftr.parquet")
prim = F.atype.fillna("none").str.split("+").str[0]
F["cls"] = prim.map({c: i for i, c in enumerate(CLS)}).fillna(0).astype(int)
F["grp"] = F.station + "_" + F.year.astype(str)
DROP = ["station", "year", "layer", "time", "label", "atype", "cls", "grp", "rep"]
FEATS = [c for c in F.columns if c not in DROP]
XF = np.ascontiguousarray(F[FEATS].to_numpy(np.float32))
yF = F.cls.to_numpy(); grpF = F.grp.to_numpy()
F = F[["station", "year", "layer", "time", "label", "cls", "atype"]].copy(); gc.collect()

import pyarrow.parquet as pq
pf = pq.ParquetFile(P + AUG)
nA = pf.metadata.num_rows
XA = np.empty((nA, len(FEATS)), np.float32); yA = np.empty(nA, np.int64); grpA = np.empty(nA, object)
pos = 0
for rb in pf.iter_batches(batch_size=150_000, columns=["station", "year", "cls"] + FEATS):
    d = rb.to_pandas(); n = len(d)
    XA[pos:pos + n] = d[FEATS].to_numpy(np.float32)
    yA[pos:pos + n] = d.cls.to_numpy(); grpA[pos:pos + n] = (d.station + "_" + d.year.astype(str)).to_numpy()
    pos += n; del d, rb; gc.collect()
print(len(FEATS), "feats; aug", XA.shape, flush=True)

params = dict(objective="multiclass", num_class=len(CLS), learning_rate=0.05,
              num_leaves=127, min_data_in_leaf=60, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              verbose=-1, num_threads=2, seed=0)
NROUND = 500
Pm = np.zeros((len(F), len(CLS)), dtype=np.float32)
for g in sorted(np.unique(grpF)):
    va = grpF == g
    ma = grpA != g
    nf, na = int((~va).sum()), int(ma.sum())
    Xtr = np.empty((nf + na, len(FEATS)), np.float32)
    Xtr[:nf] = XF[~va]; Xtr[nf:] = XA[ma]
    ytr = np.concatenate([yF[~va], yA[ma]])
    w = np.concatenate([np.full((~va).sum(), 1.0), np.full(ma.sum(), 0.6)])
    dtr = lgb.Dataset(Xtr, ytr, weight=w, feature_name=FEATS, free_raw_data=True).construct()
    del Xtr; gc.collect()
    m = lgb.train(params, dtr, num_boost_round=NROUND)
    del dtr; gc.collect()
    Pm[va] = m.predict(XF[va]).astype(np.float32)
    y = F.label.to_numpy()[va]
    p = 1 - Pm[va, 0]
    b = max((2 * ((p > t) & (y == 1)).sum() / max(1, 2 * ((p > t) & (y == 1)).sum() + ((p > t) & (y == 0)).sum() + ((p <= t) & (y == 1)).sum()), t) for t in np.arange(0.02, 0.95, 0.02))
    print(f"{g}: F1 {b[0]:.4f} @{b[1]:.2f}", flush=True)
    del m
np.save(P + OUT, Pm)
y = F.label.to_numpy(); p = 1 - Pm[:, 0]
f1 = lambda pr: 2 * ((pr == 1) & (y == 1)).sum() / max(1, 2 * ((pr == 1) & (y == 1)).sum() + ((pr == 1) & (y == 0)).sum() + ((pr == 0) & (y == 1)).sum())
b = max((f1((p > t).astype(int)), t) for t in np.arange(0.02, 0.98, 0.02))
print("OOF pointwise F1", round(b[0], 6), "thr", round(b[1], 2))
prim2 = F.atype.fillna("none")
K = F[["station", "year", "layer", "time", "label", "cls"]].copy()
K["atype"] = prim2
K.to_parquet(P + "oof_keys2.parquet")
print(K.assign(pred=(p > b[1]).astype(int)).groupby(prim2).pred.agg(["size", "mean"]).sort_values("size", ascending=False).head(8).to_string())
