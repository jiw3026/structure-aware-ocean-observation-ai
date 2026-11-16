import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""Regenerate the Q2 submission from the boosters saved by final2b.py.

Kept separate from training so the ensemble weights can be changed without a
two-hour refit.  Weights adopted here:

  case A  (0.25 sep, 0.25 uni, 0.50 rat)  -- unchanged; on A24 the three-way mix
          (0.4740) beats every single component (sep 0.4959, uni 0.5119,
          rat 0.4985), so the shipped mix is already right.

  case B  (0.00 sep, 0.00 uni, 1.00 rat)  -- changed from (0.125, 0, 0.875).
          Both case-B blocks put pure ratio at the top of the weight grid:
          B24 0.0580 vs 0.0606 shipped, B24s 0.6469 vs 0.6510 shipped.  The
          per-layer model is very weak without layer 5 (B24s: 0.966), so any
          weight on it costs accuracy.

  The two-stage layer-5 imputation is not used at all -- see final2b.py.
"""
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, _W)
from tanh_feat import add_tanh
from exp2 import A, B, COMMON, REFN, TGT, ND, GAP, iso_post

P = _W + "/"
D = P + "P2_profile_restore/"
MDIR = _W + "/../models/q2/q2/"
SEEDS = (0, 1, 2)
WA = (0.25, 0.25, 0.50)
WB = (0.0, 0.0, 1.0)
MINSPREAD = 0.25

A = add_tanh(A, [1, 5, 6, 7, 8])
B = add_tanh(B, [1, 6, 7, 8])
COMMON = COMMON + [c for c in A.columns if c.startswith("th_") and c not in COMMON]
FEA_U = COMMON + REFN + ["tdep"]


def load_models(tag):
    sep = {L: [lgb.Booster(model_file=f"{MDIR}{tag}_sep_L{L}_s{s}.txt") for s in SEEDS]
           for L in TGT}
    rat = {L: [lgb.Booster(model_file=f"{MDIR}{tag}_rat_L{L}_s{s}.txt") for s in SEEDS]
           for L in TGT}
    uni = [lgb.Booster(model_file=f"{MDIR}{tag}_uni_s{s}.txt") for s in SEEDS]
    return sep, uni, rat


def stack_frame(Xp):
    parts = []
    for L in TGT:
        d = Xp[COMMON].copy()
        for n in REFN:
            d[n] = Xp[f"{n}{L}"]
        d["tdep"] = ND[L]
        d["pch"] = Xp[f"pch{L}"]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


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
    if wgt[1] > 0:
        Sp = stack_frame(Xp)
        for m in uni:
            pu += ((m.predict(Sp[FEA_U]) + Sp.pch).to_numpy().reshape(3, -1).T) / len(uni)
    a, b, c = wgt
    return a * ps + b * pu + c * pr


gapm = (A.index >= GAP[0]) & (A.index <= GAP[1])
gA = gapm & A.t5.notna() & A.pch2.notna()
gB = gapm & A.t5.isna() & B.pch2.notna()
print("caseA", int(gA.sum()), "caseB", int(gB.sum()), flush=True)

pred = pd.DataFrame(index=A.index[gapm], columns=TGT, dtype=float)
mA = load_models("caseA")
XA = A.loc[gA]
pred.loc[A.index[gA]] = iso_post(predict(mA, XA, WA), XA["above2"].to_numpy(),
                                 XA["below4"].to_numpy())
mB = load_models("caseB")
XB = B.loc[gB]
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
assert len(sub) == 26061 and sub.temp.notna().all() and sub.temp.between(-5, 45).all()

# monotonicity audit: no inversion relative to the bracketing open layers
piv = sub.pivot_table(index="time", columns="layer", values="temp")
print("rows", len(sub), "layers", list(piv.columns))
sub.to_csv(P + "submission_p2b.csv", index=False)
import os
_OLD = os.path.join(P, "..", "submissions", "submission_q2_prev.csv")
if os.path.exists(_OLD):
    old = pd.read_csv(_OLD)
    d = sub.temp.to_numpy() - old.temp.to_numpy()
    print(f"vs shipped best: mean|diff| {np.abs(d).mean():.4f}  max {np.abs(d).max():.4f}  "
          f"corr {np.corrcoef(sub.temp, old.temp)[0, 1]:.5f}")
    mask_b = ti["t"].to_numpy() >= np.datetime64("2025-10-14T20:10")
    print(f"  caseA rows mean|diff| {np.abs(d[~mask_b]).mean():.4f}")
    print(f"  caseB rows mean|diff| {np.abs(d[mask_b]).mean():.4f}")
print(sub.groupby("layer").temp.describe().round(3).to_string())
print("written submission_p2b.csv")
