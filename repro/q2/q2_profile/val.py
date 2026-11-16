import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""Block validation harness reproducing the final2.py configuration exactly.

Every improvement card is measured against this so the comparison is apples to
apples: same blocks, same buffers, same seasonal weights, same 3-component
ensemble weights, same isotonic post-processing.

usage: python3 val.py <block> [--seeds N] [--extra tanh] [--seas X]
"""
import argparse
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, _W)
import feat2 as F
from exp2 import A, B, COMMON, REFN, TGT, ND, GAP, PAR, iso_post

P = _W + "/"
PAR = {**PAR, "feature_fraction": 0.7}
NR = 600
SEAS_A, SEAS_B = 3.0, 4.5
WA = (0.25, 0.25, 0.50)
WB = (0.125, 0.0, 0.875)
MINSPREAD = 0.25
BLOCKS = {
    "A24": ("2024-09-01", "2024-10-14"),
    "B24": ("2024-10-14", "2024-10-31 23:50"),
    "A25": ("2025-07-15", "2025-08-31 23:50"),
    "B25": ("2025-11-01", "2025-11-30 23:50"),
    # case B during a strongly stratified season -- the honest analogue of the
    # Oct 14-31 test sub-period, which B24 (already near-isothermal) understates
    "B24s": ("2024-09-01", "2024-10-14"),
    # second stratified case-B block, same year and same sensors as the test set
    "B25s": ("2025-07-15", "2025-08-31 23:50"),
}
EXTRA_COLS = []


def add_extra(kind):
    """Attach extra feature columns to the global A / B frames."""
    global A, B, COMMON, EXTRA_COLS
    if not kind:
        return
    if "tanh" in kind:
        from tanh_feat import add_tanh
        A = add_tanh(A, [1, 5, 6, 7, 8])
        B = add_tanh(B, [1, 6, 7, 8])
        new = [c for c in A.columns if c.startswith("th_")]
        EXTRA_COLS = new
        COMMON = COMMON + [c for c in new if c not in COMMON]
        print("extra tanh cols:", len(new), flush=True)


def masks(X, bn):
    b0, b1 = [pd.Timestamp(v) for v in BLOCKS[bn]]
    va = (X.index >= b0) & (X.index <= b1)
    buf = (X.index >= b0 - pd.Timedelta("3D")) & (X.index <= b1 + pd.Timedelta("3D"))
    gapm = (X.index >= GAP[0]) & (X.index <= GAP[1])
    return va, buf, gapm


def core(X, bn, need_t5):
    va, buf, gapm = masks(X, bn)
    ok = A[[f"t{L}" for L in TGT]].notna().all(axis=1) & \
        X[[f"pch{L}" for L in TGT]].notna().all(axis=1)
    if need_t5:
        ok = ok & A.t5.notna()
    return ok & ~buf & ~gapm, ok & va


def seas_w(idx, seas):
    dd = np.minimum(np.abs(A.loc[idx, "doy"] - 274), 365.25 - np.abs(A.loc[idx, "doy"] - 274))
    return np.exp(-(dd / 60.0) ** 2 * seas).to_numpy()


def stack_frame(X, rows, with_y=False):
    parts = []
    for L in TGT:
        d = X.loc[rows, COMMON].copy()
        for n in REFN:
            d[n] = X.loc[rows, f"{n}{L}"]
        d["tdep"] = ND[L]
        if with_y:
            d["y"] = A.loc[rows, f"t{L}"]
        d["pch"] = X.loc[rows, f"pch{L}"]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def fit_predict(Xtr, tr, Xpr, seeds, seas, wgt):
    """Train the three components on Xtr[tr] and predict on Xpr (a frame)."""
    fea_u = COMMON + REFN + ["tdep"]
    w = seas_w(tr, seas)
    n = len(Xpr)
    ps = np.zeros((n, 3)); pu = np.zeros((n, 3)); pr = np.zeros((n, 3))
    ab_t = Xtr.loc[tr, "above2"].to_numpy(); bl_t = Xtr.loc[tr, "below4"].to_numpy()
    spr_t = ab_t - bl_t
    okr = np.abs(spr_t) > MINSPREAD
    ab = Xpr["above2"].to_numpy(); bl = Xpr["below4"].to_numpy(); spr = ab - bl
    deg = np.abs(spr) <= MINSPREAD
    for j, L in enumerate(TGT):
        cols = COMMON + [f"{n_}{L}" for n_ in REFN]
        y = (A[f"t{L}"] - Xtr[f"pch{L}"])[tr]
        rr = np.clip((A[f"t{L}"][tr].to_numpy()[okr] - bl_t[okr]) / spr_t[okr], -0.3, 1.3)
        for s in seeds:
            p = {**PAR, "seed": s, "bagging_seed": s + 5, "feature_fraction_seed": s + 11}
            m = lgb.train(p, lgb.Dataset(Xtr.loc[tr, cols], y, weight=w), num_boost_round=NR)
            ps[:, j] += (m.predict(Xpr[cols]) + Xpr[f"pch{L}"]) / len(seeds)
            m2 = lgb.train(p, lgb.Dataset(Xtr.loc[tr, cols][okr], rr, weight=w[okr]),
                           num_boost_round=NR)
            pr[:, j] += (bl + m2.predict(Xpr[cols]) * spr) / len(seeds)
        pr[deg, j] = ps[deg, j]
    S = stack_frame(Xtr, tr, with_y=True)
    Sp = stack_frame(Xpr, np.ones(len(Xpr), bool))
    ws = np.concatenate([w] * 3)
    for s in seeds:
        p = {**PAR, "seed": s, "bagging_seed": s + 5, "feature_fraction_seed": s + 11}
        m = lgb.train(p, lgb.Dataset(S[fea_u], S.y - S.pch, weight=ws), num_boost_round=NR)
        pu += ((m.predict(Sp[fea_u]) + Sp.pch).to_numpy().reshape(3, -1).T) / len(seeds)
    a, b, c = wgt
    return a * ps + b * pu + c * pr, (ps, pu, pr)


def impute_t5(bn, seas):
    va, buf, gapm = masks(B, bn)
    cols = [c for c in COMMON if not c.startswith(("t5", "s5", "d5"))]
    ok = A.t5.notna() & B.pch2.notna()
    tr = ok & ~buf & ~gapm
    m = lgb.train({**PAR, "seed": 3}, lgb.Dataset(B.loc[tr, cols], A.loc[tr, "t5"],
                  weight=seas_w(tr, seas)), num_boost_round=NR)
    pr = pd.Series(np.nan, index=B.index)
    tgt = va & B.pch2.notna()
    pr[tgt] = m.predict(B.loc[tgt, cols])
    hh = tgt & A.t5.notna()
    err = np.sqrt(((pr[hh] - A.t5[hh]) ** 2).mean()) if hh.sum() else np.nan
    print(f"  t5 imputation RMSE on {bn}: {err:.4f} (n={int(hh.sum())})", flush=True)
    return pr


def build_imputed(t5hat, rows):
    sub = B.loc[rows].copy()
    sub["t5"] = t5hat[rows].to_numpy()
    sub["d5"] = ND[5] + sub["tide"].fillna(0)
    sub = F.add_struct(sub)
    sub = F.add_ref(sub, [1, 5, 6, 7, 8])
    if EXTRA_COLS:
        from tanh_feat import add_tanh
        sub = add_tanh(sub, [1, 5, 6, 7, 8])
    return sub


def report(nm, bn, pv, yv, refv, n):
    r = float(np.sqrt(((pv - yv) ** 2).mean()))
    per = np.sqrt(((pv - yv) ** 2).mean(0))
    ref = float(np.sqrt(((refv - yv) ** 2).mean()))
    print(f"  [{nm}] {bn}: {r:.4f} (pchip ref {ref:.4f}) per-layer {np.round(per, 4)} n={n}",
          flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("block")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    add_extra(a.extra)
    seeds = tuple(range(a.seeds))
    bn = a.block
    caseA = bn.startswith("A")
    X = A if caseA else B
    seas = SEAS_A if caseA else SEAS_B
    wgt = WA if caseA else WB
    tr, vm = core(X, bn, caseA)
    print(f"block {bn}: train {int(tr.sum())} val {int(vm.sum())} extra={a.extra}", flush=True)
    yv = A.loc[vm, [f"t{L}" for L in TGT]].to_numpy()
    refv = X.loc[vm, [f"pch{L}" for L in TGT]].to_numpy()
    ab, be = X.loc[vm, "above2"].to_numpy(), X.loc[vm, "below4"].to_numpy()

    raw, comp = fit_predict(X, tr, X.loc[vm], seeds, seas, wgt)
    report("direct", bn, iso_post(raw, ab, be), yv, refv, int(vm.sum()))
    ps, pu, pr = comp
    store = {"y": yv, "ref": refv, "above": ab, "below": be,
             "sep": ps, "uni": pu, "rat": pr}
    for nm, cc in [("sep", ps), ("uni", pu), ("rat", pr)]:
        report(nm, bn, iso_post(cc, ab, be), yv, refv, int(vm.sum()))

    if not caseA:
        # two-stage: impute layer 5, then run the case-A model on the repaired profile
        t5h = impute_t5(bn, seas)
        XI = build_imputed(t5h, vm)
        trA, _ = core(A, bn, True)
        raw2, _ = fit_predict(A, trA, XI, seeds, SEAS_A, WA)
        p2 = iso_post(raw2, XI["above2"].to_numpy(), XI["below4"].to_numpy())
        report("twostage", bn, p2, yv, refv, int(vm.sum()))
        p1 = iso_post(raw, ab, be)
        for w in [0.3, 0.5, 0.7]:
            report(f"blend{w}", bn, w * p1 + (1 - w) * p2, yv, refv, int(vm.sum()))
        store["two"] = p2

    tag = f"{bn}{'_' + a.extra if a.extra else ''}"
    np.savez(P + f"comp_{tag}.npz", **store)
    print("saved components ->", f"comp_{tag}.npz", flush=True)


if __name__ == "__main__":
    main()
