import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""P1 post-processing v6: target the two families that carry 93% of the misses.

Diagnosis (OOF, post_cfg5 operating point): precision 0.944 but recall 0.827, and the
missed mass is almost entirely offset (54.4% of weighted FN, recall 0.633) and drift
(39.1%, recall 0.737).  noise (0.979) and flatline (0.991) are essentially solved.
Long events are detected only over 87% of their span, i.e. the detector finds the middle
of an offset/drift episode and loses the onset and the tail.

Two unexplored axes:
  1. `dilate` -- post5 hard-coded it to 0 and never searched it.  It directly addresses
     the lost onsets/tails of long events.
  2. a SECOND detector run on p_offset + p_drift with its own, lower thresholds, OR-ed
     into the primary mask.  These two families are long-lived and low-amplitude, so they
     tolerate a lower threshold with a longer minimum run length -- a trade the single
     global operating point cannot express.

Selection is by leave-one-station-year-out transfer: the config is chosen on a subset of
station-year groups and scored on the held-out groups, so a config that merely fits the
grid to this OOF cannot be adopted.  Never uses the public leaderboard.
"""
import numpy as np, pandas as pd, json, warnings, itertools, time, os
warnings.filterwarnings("ignore")

P = _W + "/"
OOF = os.environ.get("OOF", "oof_proba2.npy")
K = pd.read_parquet(P + "oof_keys2.parquet")
Pm = np.load(P + OOF)
K["sid"] = K.station + "_" + K.year.astype(str) + "_" + K.layer.astype(str)
order = np.lexsort((K.time.values, K.sid.values))
K = K.iloc[order].reset_index(drop=True); Pm = Pm[order]
y = K.label.to_numpy() == 1
bounds, st = [], 0
for sid, g in K.groupby("sid", sort=False):
    bounds.append((st, st + len(g))); st += len(g)
share = {"G-ORS": 0.097, "I-ORS": 0.441, "S-ORS": 0.462}
cnt = K.station.value_counts(normalize=True).to_dict()
wt = K.station.map({s: share[s] / cnt[s] for s in share}).to_numpy()
grp = (K.station + "_" + K.year.astype(str)).to_numpy()
GROUPS = sorted(set(grp))


def f1w(pr, m=None):
    if m is None:
        m = slice(None)
    tp = (wt[m] * (pr[m] & y[m])).sum(); fp = (wt[m] * (pr[m] & ~y[m])).sum()
    fn = (wt[m] * (~pr[m] & y[m])).sum()
    return 2 * tp / max(1e-9, 2 * tp + fp + fn)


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
p_od = Pm[:, 4] + Pm[:, 5]                 # offset + drift
extra = (p_flat > 0.5) | (p_spike > 0.3)

BASE = json.load(open(P + "post_cfg5.json"))
SA = sm(p_any, BASE["wa"])
SOD = {w: sm(p_od, w) for w in (12, 18, 24)}
base_mask = hyst(SA, BASE["hi"], BASE["lo"])

# candidate configs: (dilate, od_wa, od_hi, od_lo, od_ml) -- od_* = None disables the 2nd pass
CAND = []
for dil in [0, 3, 6, 12, 18, 24]:
    CAND.append((dil, None, None, None, None))
for dil in [0, 6, 12]:
    for w in (12, 18, 24):
        for hi in (0.30, 0.40, 0.50):
            for lo in (0.10, 0.15, 0.20, 0.25):
                if lo >= hi:
                    continue
                for ml in (36, 72, 144):
                    CAND.append((dil, w, hi, lo, ml))


def build(c):
    dil, w, hi, lo, ml = c
    pr = morph(base_mask, BASE["close_gap"], BASE["min_len"], dil) | extra
    if w is not None:
        second = morph(hyst(SOD[w], hi, lo), BASE["close_gap"], ml, 0)
        pr = pr | second
    return pr


t0 = time.time()
MASKS = {}
for i, c in enumerate(CAND):
    MASKS[c] = build(c)
    if i % 40 == 0:
        print(f"  built {i}/{len(CAND)}  {time.time()-t0:.0f}s", flush=True)

cur = MASKS[(0, None, None, None, None)]
print(f"\ncurrent config: overall wF1 {f1w(cur):.5f}  posrate {cur.mean()*100:.3f}%", flush=True)

# --- honest leave-one-group-out transfer ---
gcode = pd.Categorical(grp, categories=GROUPS).codes.astype(np.int64)
NG = len(GROUPS)
STAT = {}
for c, pr in MASKS.items():
    STAT[c] = np.stack([np.bincount(gcode, weights=wt * (pr & y), minlength=NG),
                        np.bincount(gcode, weights=wt * (pr & ~y), minlength=NG),
                        np.bincount(gcode, weights=wt * (~pr & y), minlength=NG)])
print(f"stats built {time.time()-t0:.0f}s", flush=True)

CUR = (0, None, None, None, None)
ALLG = np.ones(NG, bool)


def f1_from(c, gmask):
    tp, fp, fn = STAT[c][:, gmask].sum(1)
    return 2 * tp / max(1e-9, 2 * tp + fp + fn)


rows = sorted(((f1_from(c, ALLG), c) for c in MASKS), reverse=True)
loo = []
for gi, g in enumerate(GROUPS):
    tr = ALLG.copy(); tr[gi] = False
    te = ~tr
    bestc = max(MASKS, key=lambda k: f1_from(k, tr))
    loo.append((g, bestc, f1_from(CUR, te), f1_from(bestc, te)))

print("\ntop 12 by pooled OOF weighted F1  (dil, od_wa, od_hi, od_lo, od_ml)")
for f, c in rows[:12]:
    print(f"  {f:.5f}  posrate {MASKS[c].mean()*100:6.3f}%  {c}")

print("\nleave-one-station-year-out transfer (config chosen on the OTHER groups):")
d = []
for g, bc, f0, f1 in loo:
    d.append(f1 - f0)
    print(f"  {g:<12} current {f0:.5f} -> selected {f1:.5f}  ({f1-f0:+.5f})  {bc}")
print(f"\n  mean transfer delta {np.mean(d):+.5f}   positive in {sum(x>0 for x in d)}/{len(d)} groups")
json.dump({"candidates": len(CAND), "best_pooled_wF1": rows[0][0],
           "best_cfg": str(rows[0][1]), "loo_mean_delta": float(np.mean(d))},
          open(P + "post6_report.json", "w"), default=str)
print("saved post6_report.json")
