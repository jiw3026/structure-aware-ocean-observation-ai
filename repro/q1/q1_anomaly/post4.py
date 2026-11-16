import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""P1 post-processing v4: adds segment dilation and prevalence-aware selection."""
import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings("ignore")
P = _W + "/"
K = pd.read_parquet(P + "oof_keys2.parquet")
Pm = np.load(P + "oof_proba2.npy")
K["sid"] = K.station + "_" + K.year.astype(str) + "_" + K.layer.astype(str)
order = np.lexsort((K.time.values, K.sid.values))
K = K.iloc[order].reset_index(drop=True); Pm = Pm[order]
y = K.label.to_numpy()
bounds = []
st = 0
for sid, g in K.groupby("sid", sort=False):
    bounds.append((st, st + len(g))); st += len(g)
share = {"G-ORS": 0.097, "I-ORS": 0.441, "S-ORS": 0.462}
cnt = K.station.value_counts(normalize=True).to_dict()
wt = K.station.map({s: share[s] / cnt[s] for s in share}).to_numpy()


def f1w(pr):
    tp = (wt * ((pr) & (y == 1))).sum(); fp = (wt * ((pr) & (y == 0))).sum(); fn = (wt * ((~pr) & (y == 1))).sum()
    return 2 * tp / max(1e-9, 2 * tp + fp + fn)


def f1p(pr):
    tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = ((~pr) & (y == 1)).sum()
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


def morph(b, cg, ml, dil):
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
best = []
for wa in [6, 12]:
    sa = sm(p_any, wa)
    for hi, lo in [(0.95, 0.5), (0.9, 0.5), (0.9, 0.4), (0.85, 0.45), (0.8, 0.4), (0.9, 0.6)]:
        base = hyst(sa, hi, lo)
        for cg in [24, 36, 48]:
            for ml in [6, 12]:
                for dil in [0, 6, 12, 18, 24]:
                    pr = morph(base, cg, ml, dil) | (p_flat > 0.5) | (p_spike > 0.3)
                    best.append((f1w(pr), f1p(pr), pr.mean(), wa, hi, lo, cg, ml, dil))
best.sort(reverse=True)
print("wF1   pooledF1  posrate  wa  hi  lo  cg  ml  dil")
for b in best[:12]:
    print(np.round(b, 4))
w, p, pos, wa, hi, lo, cg, ml, dil = best[0]
print(f"\nbest weighted {w:.6f} pooled {p:.6f} posrate {pos:.4f} (true {y.mean():.4f})")
pr = morph(hyst(sm(p_any, int(wa)), hi, lo), int(cg), int(ml), int(dil)) | (p_flat > 0.5) | (p_spike > 0.3)
for g, gi in K.groupby(K.station + "_" + K.year.astype(str)).groups.items():
    gi = np.array(gi)
    tp = (pr[gi] & (y[gi] == 1)).sum(); fp = (pr[gi] & (y[gi] == 0)).sum(); fn = ((~pr[gi]) & (y[gi] == 1)).sum()
    print("  ", g, round(2 * tp / max(1, 2 * tp + fp + fn), 4))
at = K.atype.fillna("none")
print(pd.DataFrame({"at": at, "pred": pr}).groupby("at").pred.agg(["size", "mean"]).sort_values("size", ascending=False).head(8).to_string())
json.dump(dict(mode="any", wa=int(wa), hi=float(hi), lo=float(lo), close_gap=int(cg), min_len=int(ml),
               dilate=int(dil), flat=0.5, spike=0.3), open(P + "post_cfg4.json", "w"))
print("saved post_cfg4.json")
