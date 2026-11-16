import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""P2 final, revision B.

Two changes versus final2.py, each justified by block validation:

1. **The two-stage layer-5 imputation is dropped for case B.**
   final2.py ships `0.5 * direct + 0.5 * two_stage`.  That choice was made on the
   exp3 `modeB` experiment, which used a single seed of the per-layer model only,
   no ratio component and a mild seasonal weight.  Under the *shipped*
   configuration -- which is dominated by the ratio component, WB = (0.125, 0,
   0.875) -- the ranking reverses:

       block B24s (Sep 1 - Oct 14 2024, layer 5 masked, t1-t6 = 9.1 K)
         direct        0.6560      <-- best
         two-stage     1.0980
         0.5/0.5 blend 0.8007      <-- what final2.py ships

   The mechanism is clear: layer-5 imputation error on that block is 2.5 K, and
   inserting a 2.5 K-wrong pseudo-observation at 19.59 m corrupts the reference
   profile precisely where layer 4 (14.74 m) needs it most.

   The blocks that appeared to justify the blend (B24, B25) are both nearly
   isothermal -- t1-t6 of 3.2 K and 3.0 K -- so every method scores ~0.09 there
   and they cannot discriminate.  The actual test case-B window
   (2025-10-14 20:10 - 10-31) has t1-t6 = 7.8 K, i.e. strongly stratified and
   much closer to B24s.  B24s is therefore the only informative analogue.

2. **Parametric thermocline features are added** (`tanh_feat.add_tanh`).
   Fitting T(d) = t_mix - (dT/2)(1 + tanh((d-h)/delta)) to the open layers gives
   the thermocline centre depth and thickness from the always-available deep
   layers.  Small but consistent gain on case B, where PCHIP has no information
   across the 4.19 - 30.68 m span, and neutral on case A.

Per-layer ensemble weights were tested and rejected: under leave-one-block-out
selection they scored 0.7876 against 0.7684 for the shipped global weights,
because A24 prefers the ratio component and A25 prefers the per-layer one.
"""
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, _W)
import feat2 as F
from tanh_feat import add_tanh
from exp2 import A, B, COMMON, REFN, TGT, ND, GAP, PAR, iso_post

P = _W + "/"
D = P + "P2_profile_restore/"
NR, SEEDS = 600, (0, 1, 2)
SEAS_A, SEAS_B = 3.0, 4.5
PAR = {**PAR, "feature_fraction": 0.7}
WA = (0.25, 0.25, 0.50)
WB = (0.125, 0.0, 0.875)
MINSPREAD = 0.25
MDIR = _W + "/../models/q2/q2/"
os.makedirs(MDIR, exist_ok=True)

# ---- attach thermocline features
A = add_tanh(A, [1, 5, 6, 7, 8])
B = add_tanh(B, [1, 6, 7, 8])
TH = [c for c in A.columns if c.startswith("th_")]
COMMON = COMMON + [c for c in TH if c not in COMMON]
FEA_U = COMMON + REFN + ["tdep"]
print("features:", len(COMMON), "common (", len(TH), "thermocline )", flush=True)

gapm = (A.index >= GAP[0]) & (A.index <= GAP[1])
okT = A[[f"t{L}" for L in TGT]].notna().all(axis=1)


def wts(idx, seas):
    dd = np.minimum(np.abs(A.loc[idx, "doy"] - 274), 365.25 - np.abs(A.loc[idx, "doy"] - 274))
    return np.exp(-(dd / 60.0) ** 2 * seas).to_numpy()


def train_set(X, need_t5):
    ok = okT & X[[f"pch{L}" for L in TGT]].notna().all(axis=1) & ~gapm
    if need_t5:
        ok &= A.t5.notna()
    return ok


def stack_frame(X, rows=None, with_y=False):
    parts = []
    sel = slice(None) if rows is None else rows
    for L in TGT:
        d = X.loc[sel, COMMON].copy()
        for n in REFN:
            d[n] = X.loc[sel, f"{n}{L}"]
        d["tdep"] = ND[L]
        d["pch"] = X.loc[sel, f"pch{L}"]
        if with_y:
            d["y"] = A.loc[sel, f"t{L}"]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def fit_models(X, tr, tag, seas):
    sep, uni, rat = {}, [], {}
    w = wts(tr, seas)
    ab_t = X.loc[tr, "above2"].to_numpy(); bl_t = X.loc[tr, "below4"].to_numpy()
    spr_t = ab_t - bl_t
    okr = np.abs(spr_t) > MINSPREAD
    for L in TGT:
        cols = COMMON + [f"{n}{L}" for n in REFN]
        y = (A[f"t{L}"] - X[f"pch{L}"])[tr]
        rr = np.clip((A[f"t{L}"][tr].to_numpy()[okr] - bl_t[okr]) / spr_t[okr], -0.3, 1.3)
        sep[L], rat[L] = [], []
        for s in SEEDS:
            p = {**PAR, "seed": s, "bagging_seed": s + 5, "feature_fraction_seed": s + 11}
            m = lgb.train(p, lgb.Dataset(X.loc[tr, cols], y, weight=w), num_boost_round=NR)
            m.save_model(f"{MDIR}{tag}_sep_L{L}_s{s}.txt"); sep[L].append(m)
            m2 = lgb.train(p, lgb.Dataset(X.loc[tr, cols][okr], rr, weight=w[okr]),
                           num_boost_round=NR)
            m2.save_model(f"{MDIR}{tag}_rat_L{L}_s{s}.txt"); rat[L].append(m2)
        print("  sep+rat fitted L", L, flush=True)
    S = stack_frame(X, tr, with_y=True)
    ws = np.concatenate([w] * 3)
    for s in SEEDS:
        p = {**PAR, "seed": s, "bagging_seed": s + 5, "feature_fraction_seed": s + 11}
        m = lgb.train(p, lgb.Dataset(S[FEA_U], S.y - S.pch, weight=ws), num_boost_round=NR)
        m.save_model(f"{MDIR}{tag}_uni_s{s}.txt"); uni.append(m)
        print("  uni fitted", s, flush=True)
    return sep, uni, rat


def predict(models, Xp, wgt):
    sep, uni, rat = models
    n = len(Xp)
    ps = np.zeros((n, 3)); pu = np.zeros((n, 3)); pr = np.zeros((n, 3))
    ab = Xp["above2"].to_numpy(); bl = Xp["below4"].to_numpy(); spr = ab - bl
    deg = np.abs(spr) <= MINSPREAD
    for j, L in enumerate(TGT):
        cols = COMMON + [f"{n_}{L}" for n_ in REFN]
        for m in sep[L]:
            ps[:, j] += (m.predict(Xp[cols]) + Xp[f"pch{L}"]) / len(sep[L])
        for m in rat[L]:
            pr[:, j] += (bl + m.predict(Xp[cols]) * spr) / len(rat[L])
        pr[deg, j] = ps[deg, j]
    Sp = stack_frame(Xp)
    for m in uni:
        pu += ((m.predict(Sp[FEA_U]) + Sp.pch).to_numpy().reshape(3, -1).T) / len(uni)
    a, b, c = wgt
    return a * ps + b * pu + c * pr


has5 = A.t5.notna()
gA = gapm & has5 & A.pch2.notna()
gB = gapm & ~has5 & B.pch2.notna()
print("gap rows: caseA", int(gA.sum()), "caseB", int(gB.sum()),
      "unusable", int(gapm.sum() - gA.sum() - gB.sum()), flush=True)

trA = train_set(A, True)
trB = train_set(B, False)
print("train rows A", int(trA.sum()), "B", int(trB.sum()), flush=True)
print("fit A models", flush=True); mA = fit_models(A, trA, "caseA", SEAS_A)
print("fit B models", flush=True); mB = fit_models(B, trB, "caseB", SEAS_B)

pred = pd.DataFrame(index=A.index[gapm], columns=TGT, dtype=float)
XA = A.loc[gA]
pred.loc[A.index[gA]] = iso_post(predict(mA, XA, WA), XA["above2"].to_numpy(),
                                 XA["below4"].to_numpy())
XB = B.loc[gB]
# direct case-B model only -- see module docstring, change (1)
pred.loc[A.index[gB]] = iso_post(predict(mB, XB, WB), XB["above2"].to_numpy(),
                                 XB["below4"].to_numpy())
print("pred nan rows", int(pred.isna().any(axis=1).sum()), flush=True)

ti = pd.read_csv(D + "test_index.csv", parse_dates=["time"])
ti["t"] = ti.time.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
bi = pd.read_csv(D + "baseline_interp.csv", parse_dates=["time"])
bi["t"] = bi.time.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
long = pred.stack().rename("temp").reset_index()
long.columns = ["t", "layer", "temp"]
out = ti.merge(long, on=["t", "layer"], how="left")
out = out.merge(bi.rename(columns={"temp": "btemp"})[["t", "layer", "btemp"]],
                on=["t", "layer"], how="left")
print("filled from baseline:", int(out.temp.isna().sum()))
out["temp"] = out.temp.fillna(out.btemp).round(4)
sub = out[["station", "layer", "time", "temp"]].copy()
sub["time"] = ti["time"].dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")
assert len(sub) == 26061 and sub.temp.notna().all()
assert sub.temp.between(-5, 45).all()
sub.to_csv(P + "submission_p2b.csv", index=False)
print(sub.groupby("layer").temp.describe().round(3).to_string())
old = pd.read_csv(P + "../repro/submissions/submission_q2.csv")
d = (sub.temp.to_numpy() - old.temp.to_numpy())
print(f"vs shipped best: mean|diff| {np.abs(d).mean():.4f} max {np.abs(d).max():.4f} "
      f"corr {np.corrcoef(sub.temp, old.temp)[0,1]:.5f}")
print("written", sub.shape)
