import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, pandas as pd, lightgbm as lgb, json, warnings, os
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")
LEADS = [3, 6, 9, 12, 18, 24]
P3 = _W + "/"
D = P3 + "P3_wave_forecast/"
CFGDIR = _W + "/../configs/q3/"
MDIR = _W + "/../models/q3/q3/"
SEEDS = 3
BOOST = 1.15

ds = pd.read_parquet(P3 + "train_ds.parquet")
ds["station"] = pd.Categorical(ds.station, categories=["G-ORS", "I-ORS", "S-ORS"]).codes
te = pd.read_parquet(P3 + "test_ds.parquet")
te["station"] = pd.Categorical(te.station, categories=["G-ORS", "I-ORS", "S-ORS"]).codes
for d in (ds, te):
    for c in d.columns:
        if d[c].dtype == bool: d[c] = d[c].astype(int)
drop = ["t0", "hs0", "fold", "case_id"] + [f"y{L}" for L in LEADS] + [f"ys{L}" for L in LEADS]
FEATS = [c for c in ds.columns if c not in drop]
assert all(c in te.columns for c in FEATS)
hs0 = ds.hs0.to_numpy(); hs0t = te.hs0.to_numpy()
INC = hs0 >= 1.0
W = np.where(hs0 >= 1.5, 1.0, 0.5)
CFG = {
    "A_delta": dict(smooth=0, logratio=0, leaves=31, lr=0.03, ff=0.5, minleaf=60),
    "B_smooth": dict(smooth=1, logratio=0, leaves=31, lr=0.03, ff=0.5, minleaf=60),
    "D_tuned": dict(smooth=1, logratio=0, leaves=63, lr=0.02, ff=0.3, minleaf=120),
    "C_log": dict(smooth=0, logratio=1, leaves=31, lr=0.03, ff=0.5, minleaf=60),
}
LOAD = os.environ.get("LOAD_MODELS", "1") == "1"
pred = {}
for tag, c in CFG.items():
    its = json.load(open(CFGDIR + f"iters_{tag}.json"))
    out = np.zeros((len(LEADS), len(te)))
    for j, L in enumerate(LEADS):
        lab = ds[f"ys{L}" if c["smooth"] else f"y{L}"].to_numpy()
        z = np.log(np.maximum(lab, 0.05) / hs0) if c["logratio"] else lab - hs0
        n = max(30, int(its[str(L)] * BOOST))
        pp = np.zeros(len(te))
        for s in range(SEEDS):
            mpath = MDIR + f"{tag}_L{L}_s{s}.txt"
            if LOAD:
                m = lgb.Booster(model_file=mpath)
            else:
                params = dict(objective="l2", learning_rate=c["lr"], num_leaves=c["leaves"], min_data_in_leaf=c["minleaf"],
                              feature_fraction=c["ff"], bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                              verbose=-1, num_threads=2, seed=s, bagging_seed=s + 7, feature_fraction_seed=s + 13)
                m = lgb.train(params, lgb.Dataset(ds.loc[INC, FEATS], z[INC], weight=W[INC]), num_boost_round=n)
                m.save_model(mpath)
            pp += m.predict(te[FEATS]) / SEEDS
        out[j] = hs0t * np.exp(pp) if c["logratio"] else hs0t + pp
        print(tag, L, n, round(float(out[j].mean()), 3), flush=True)
    pred[tag] = np.clip(out, 0, 30)

DESC = ["hs_last", "hs_m3", "hs_m6", "hs_m12", "hs_m24", "hs_sl3", "hs_sl6", "hs_sl12",
        "wspd_m1", "wspd_m3", "wspd_m6", "wspd_m12", "wspd_sl6", "wspd_sl12",
        "tp_last", "caph_t6", "caph_t12", "align", "hs_gap", "wvdir_sin3", "wvdir_cos3", "wdir_sin3", "wdir_cos3"]
mu, sd, wts = np.load(CFGDIR + "analog_norm.npy")
med = np.nanmedian(ds[DESC].to_numpy(float), axis=0)
def zf(df):
    A = df[DESC].to_numpy(float); A = np.where(np.isnan(A), med, A); return (A - mu) / sd * wts
nn = NearestNeighbors(n_neighbors=60).fit(zf(ds))
d, i = nn.kneighbors(zf(te)); wk = 1.0 / (d + 0.5); wk /= wk.sum(1, keepdims=True)
R = np.stack([ds[f"ys{L}"].to_numpy() / hs0 for L in LEADS], 1)
pred["analog"] = np.stack([hs0t * (R[:, j][i] * wk).sum(1) for j in range(len(LEADS))])

bw = json.load(open(CFGDIR + "blend_w.json")); tags = bw["tags"]
raw_station = pd.read_parquet(P3 + "test_ds.parquet").station
rows = []
for j, L in enumerate(LEADS):
    w = np.array(bw["per_lead"][str(L)]["w"]); b = bw["per_lead"][str(L)]["bias"]
    X = np.stack([pred[t][j] if t != "persist" else hs0t for t in tags], 1)
    p = np.clip(X @ w + b, 0.05, 30)
    rows.append(pd.DataFrame({"case_id": te.case_id, "station": raw_station, "lead_h": L, "hs_pred": np.round(p, 4)}))
sub = pd.concat(rows)
idx = pd.read_csv(D + "test_index.csv")
sub = idx.merge(sub, on=["case_id", "station", "lead_h"], how="left")
assert sub.hs_pred.notna().all() and len(sub) == 1200
sub.to_csv(P3 + "submission_q3.csv", index=False)
print("written", P3 + "submission_q3.csv", sub.shape)
