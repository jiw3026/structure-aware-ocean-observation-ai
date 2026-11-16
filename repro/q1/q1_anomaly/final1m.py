import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, pandas as pd, lightgbm as lgb, warnings, json, os, sys, gc
warnings.filterwarnings("ignore")
P = _W + "/"
AUG = sys.argv[1] if len(sys.argv) > 1 else "faug.parquet"
CFG = sys.argv[2] if len(sys.argv) > 2 else "post_cfg4.json"
MDIR = _W + "/../models/q1/q1/"
os.makedirs(MDIR, exist_ok=True)
D = P + "P1_qc_anomaly/"
CLS = ["none", "spike", "noise", "flatline", "offset", "drift"]
F = pd.read_parquet(P + "ftr.parquet")
T = pd.read_parquet(P + "fte.parquet")
prim = F.atype.fillna("none").str.split("+").str[0]
F["cls"] = prim.map({c: i for i, c in enumerate(CLS)}).fillna(0).astype(int)
DROP = ["station", "year", "layer", "time", "label", "atype", "cls", "grp", "rep"]
FEATS = [c for c in F.columns if c not in DROP]
XT = np.ascontiguousarray(T[FEATS].to_numpy(np.float32))
Pm = np.zeros((len(T), len(CLS)))
SEEDS = 2
if os.environ.get("LOAD_MODELS") == "1":   # 저장된 가중치로 예측만 수행 (학습 생략)
    del F; gc.collect()
    for s in range(SEEDS):
        m = lgb.Booster(model_file=f"{MDIR}lgbm_6class_seed{s}.txt")
        Pm += m.predict(XT) / SEEDS
        print("seed", s, "loaded", flush=True)
else:
    XF = np.ascontiguousarray(F[FEATS].to_numpy(np.float32)); yF = F.cls.to_numpy(); nF = len(F)
    del F; gc.collect()
    A = pd.read_parquet(P + AUG, columns=["cls"] + FEATS)
    XA = np.ascontiguousarray(A[FEATS].to_numpy(np.float32)); yA = A.cls.to_numpy(); nA = len(A)
    del A; gc.collect()
    params = dict(objective="multiclass", num_class=len(CLS), learning_rate=0.05,
                  num_leaves=127, min_data_in_leaf=60, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  verbose=-1, num_threads=2)
    Xtr = np.concatenate([XF, XA]); del XF, XA; gc.collect()
    ytr = np.concatenate([yF, yA])
    w = np.concatenate([np.full(nF, 1.0), np.full(nA, 0.6)])
    dtr = lgb.Dataset(Xtr, ytr, weight=w, feature_name=FEATS, free_raw_data=False)
    for s in range(SEEDS):
        m = lgb.train({**params, "seed": s, "bagging_seed": s + 7, "feature_fraction_seed": s + 13},
                      dtr, num_boost_round=500)
        m.save_model(f"{MDIR}lgbm_6class_seed{s}.txt")
        Pm += m.predict(XT) / SEEDS
        print("seed", s, "done", flush=True)
np.save(P + "test_proba.npy", Pm)

# ---- post-processing (config tuned on OOF)
cfg = json.load(open(P + CFG))
K = T[["station", "year", "layer", "time"]].copy()
K["sid"] = K.station + "_" + K.year.astype(str) + "_" + K.layer.astype(str)
order = np.lexsort((K.time.values, K.sid.values))
K = K.iloc[order].reset_index(drop=True)
Pm = Pm[order]
bounds = []
st = 0
for sid, g in K.groupby("sid", sort=False):
    bounds.append((st, st + len(g))); st += len(g)


def sm(v, wd):
    if wd <= 1:
        return v
    s = pd.Series(v); out = np.empty_like(v)
    for a, z in bounds:
        out[a:z] = s.iloc[a:z].rolling(wd, center=True, min_periods=1).mean().to_numpy()
    return out


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def hyst(v, hi, lo):
    out = np.zeros(len(v), bool)
    for a, z in bounds:
        seg = v[a:z]; o = np.zeros(len(seg), bool)
        for s0, e0 in runs(seg > lo):
            if (seg[s0:e0] > hi).any():
                o[s0:e0] = True
        out[a:z] = o
    return out


def morph(b, cg, ml):
    out = b.copy()
    for a, z in bounds:
        seg = out[a:z].copy()
        if cg > 0:
            for s0, e0 in runs(~seg):
                if e0 - s0 <= cg and s0 > 0 and e0 < len(seg):
                    seg[s0:e0] = True
        if ml > 1:
            for s0, e0 in runs(seg):
                if e0 - s0 < ml:
                    seg[s0:e0] = False
        out[a:z] = seg
    return out


p_any = 1 - Pm[:, 0]
sa = sm(p_any, cfg["wa"])
pred = morph(hyst(sa, cfg["hi"], cfg["lo"]), cfg["close_gap"], cfg["min_len"]) | (Pm[:, 3] > cfg["flat"]) | (Pm[:, 1] > cfg["spike"])
K["label"] = pred.astype(int)
amax = Pm[:, 1:].argmax(1) + 1
K["anomaly_type"] = np.where(pred, np.array(CLS)[amax], "")
print("test positive rate", round(K.label.mean(), 4))
print(K[K.label == 1].anomaly_type.value_counts().to_dict())
print(K.groupby("station").label.mean().round(4).to_dict())

sub = pd.read_csv(D + "sample_submission.csv")
key = ["station", "year", "layer", "time"]
K["time"] = K.time.dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")
out = sub[key].merge(K[key + ["label", "anomaly_type"]], on=key, how="left")
assert out.label.notna().all() and len(out) == len(sub)
out["label"] = out.label.astype(int)
out["anomaly_type"] = out.anomaly_type.fillna("")
out.to_csv(P + os.environ.get("OUT", "submission_p1.csv"), index=False)
print("written", out.shape, out.label.mean().round(4))
