import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""P1 post-processing v5: finer / lower threshold grid + smoothing widths.

Motivation: OOF positive rate under post4's best config is 3.76% vs true 4.14%, and
the submission that scored best on the leaderboard had MORE positives (3.72%) than
the packaged one (3.61%) -- both facts point the same way: the detector is
conservative, and the F1-optimal operating point is at lower thresholds than the
post4 grid explored (lo >= 0.4, hi >= 0.8).  Selection is by station-year weighted
F1 on the 4-fold OOF, never on the public split.
"""
import numpy as np, pandas as pd, json, warnings, os, sys, itertools, time
warnings.filterwarnings("ignore")
P = _W + "/"
OOF = os.environ.get("OOF", "oof_proba2.npy")
CFGOUT = os.environ.get("CFGOUT", "post_cfg5.json")
K = pd.read_parquet(P + "oof_keys2.parquet")
Pm = np.load(P + OOF)
K["sid"] = K.station + "_" + K.year.astype(str) + "_" + K.layer.astype(str)
order = np.lexsort((K.time.values, K.sid.values))
K = K.iloc[order].reset_index(drop=True); Pm = Pm[order]
y = K.label.to_numpy() == 1
bounds = []
st = 0
for sid, g in K.groupby("sid", sort=False):
    bounds.append((st, st + len(g))); st += len(g)
share = {"G-ORS": 0.097, "I-ORS": 0.441, "S-ORS": 0.462}
cnt = K.station.value_counts(normalize=True).to_dict()
wt = K.station.map({s: share[s] / cnt[s] for s in share}).to_numpy()
grp = (K.station + "_" + K.year.astype(str)).to_numpy()


def f1w(pr):
    tp = (wt * (pr & y)).sum(); fp = (wt * (pr & ~y)).sum(); fn = (wt * (~pr & y)).sum()
    return 2 * tp / max(1e-9, 2 * tp + fp + fn)


def f1p(pr):
    tp = (pr & y).sum(); fp = (pr & ~y).sum(); fn = (~pr & y).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def sm(v, w):
    if w <= 1:
        return v
    s = pd.Series(v); out = np.empty_like(v)
    for a, z in bounds:
        out[a:z] = s.iloc[a:z].rolling(w, center=True, min_periods=1).mean().to_numpy()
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


def morph(b, cg, ml, dil=0):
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
        if dil > 0:
            new = seg.copy()
            for s0, e0 in runs(seg):
                new[max(0, s0 - dil):min(len(seg), e0 + dil)] = True
            seg = new
        out[a:z] = seg
    return out


p_any = 1 - Pm[:, 0]
p_flat, p_spike = Pm[:, 3], Pm[:, 1]
extra = (p_flat > 0.5) | (p_spike > 0.3)
best = []
t0 = time.time()
SM = {wa: sm(p_any, wa) for wa in [3, 6, 12, 18]}
for wa, sa in SM.items():
    for hi in [0.6, 0.7, 0.8, 0.9]:
        for lo in [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
            if lo >= hi:
                continue
            base = hyst(sa, hi, lo)
            for cg in [36, 48, 72]:
                for ml in [6, 12, 18]:
                    pr = morph(base, cg, ml) | extra
                    best.append((f1w(pr), f1p(pr), pr.mean(), wa, hi, lo, cg, ml))
    print(f"wa {wa} done {time.time()-t0:.0f}s", flush=True)
best.sort(reverse=True)
print("wF1   pooledF1  posrate  wa  hi  lo  cg  ml")
for b in best[:15]:
    print(np.round(b, 4))
w, p, pos, wa, hi, lo, cg, ml = best[0]
print(f"\nbest weighted {w:.6f} pooled {p:.6f} posrate {pos:.4f} (true {y.mean():.4f})")
pr = morph(hyst(SM[int(wa)], hi, lo), int(cg), int(ml)) | extra
for g in np.unique(grp):
    gi = grp == g
    tp = (pr[gi] & y[gi]).sum(); fp = (pr[gi] & ~y[gi]).sum(); fn = (~pr[gi] & y[gi]).sum()
    print("  ", g, round(2 * tp / max(1, 2 * tp + fp + fn), 4))
at = K.atype.fillna("none")
print(pd.DataFrame({"at": at, "pred": pr}).groupby("at").pred.agg(["size", "mean"]).sort_values("size", ascending=False).head(8).to_string())
# robustness: how flat is the optimum? report the spread of the top 15
print("top-15 wF1 spread", round(best[0][0] - best[14][0], 5))
json.dump(dict(mode="any", wa=int(wa), hi=float(hi), lo=float(lo), close_gap=int(cg), min_len=int(ml),
               dilate=0, flat=0.5, spike=0.3), open(P + CFGOUT, "w"))
print("saved", CFGOUT)
