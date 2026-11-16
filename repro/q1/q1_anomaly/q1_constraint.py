import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""Q1 cards: (A) temporal smoothness applied consistently to the type channels,
(B) segment-level exclusivity + the published per-type duration priors.

Baseline is the shipped post_cfg5 config.  Every candidate is a FIXED setting
evaluated on all four station-year folds with no per-fold selection; adoption
requires 4/4.  Selection metric is the station-year weighted F1 (never the
public split) -- the binding rule from APPROACH_Q1_ko.md card 7.
"""
import numpy as np, pandas as pd, json, warnings, os
warnings.filterwarnings("ignore")
P = _W + "/"
K = pd.read_parquet(P + "oof_keys2.parquet")
Pm = np.load(P + "oof_proba2.npy")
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
GROUPS = np.unique(grp)
CLS = ["none", "spike", "noise", "flatline", "offset", "drift"]
# published generative durations (steps of 10 min), from the problem statement
DUR_MIN = {"spike": 1, "noise": 18, "flatline": 12, "offset": 48, "drift": 54}

def f1w(pr):
    tp = (wt * (pr & y)).sum(); fp = (wt * (pr & ~y)).sum(); fn = (wt * (~pr & y)).sum()
    return 2 * tp / max(1e-9, 2 * tp + fp + fn)

def f1g(pr, g):
    gi = grp == g
    tp = (pr[gi] & y[gi]).sum(); fp = (pr[gi] & ~y[gi]).sum(); fn = (~pr[gi] & y[gi]).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)

def sm(v, w):
    if w <= 1: return v
    s = pd.Series(v); out = np.empty_like(v, dtype=float)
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
            if (seg[s0:e0] > hi).any(): o[s0:e0] = True
        out[a:z] = o
    return out

def morph(b, cg, ml):
    out = b.copy()
    for a, z in bounds:
        seg = out[a:z].copy()
        for s0, e0 in runs(~seg):
            if e0 - s0 <= cg and s0 > 0 and e0 < len(seg): seg[s0:e0] = True
        for s0, e0 in runs(seg):
            if e0 - s0 < ml: seg[s0:e0] = False
        out[a:z] = seg
    return out

CFG = json.load(open(P + "post_cfg5.json"))
print("shipped config:", CFG)
p_any = 1 - Pm[:, 0]
SA = sm(p_any, CFG["wa"])
base_runs = morph(hyst(SA, CFG["hi"], CFG["lo"]), CFG["close_gap"], CFG["min_len"])
extra_raw = (Pm[:, 3] > CFG["flat"]) | (Pm[:, 1] > CFG["spike"])
BASE = base_runs | extra_raw
print(f"\nBASELINE weighted F1 {f1w(BASE):.6f}  posrate {BASE.mean():.4f} (true {y.mean():.4f})")
b0 = {g: f1g(BASE, g) for g in GROUPS}
for g in GROUPS: print(f"   {g}: {b0[g]:.4f}")

def report(name, pr):
    w = f1w(pr); per = {g: f1g(pr, g) for g in GROUPS}
    nimp = sum(per[g] > b0[g] + 1e-9 for g in GROUPS)
    print(f"  [{name:34s}] wF1 {w:.6f} ({w-f1w(BASE):+.6f}) pos {pr.mean():.4f} "
          + " ".join(f"{per[g]-b0[g]:+.4f}" for g in GROUPS) + f"  {nimp}/4")
    return w, nimp

# ---------------- Card A: smooth the type channels the same way p_any is ------
print("\n### Card A -- temporal smoothing of the type channels (wa steps, centred)")
for wa in [3, 6, 12]:
    pf, ps = sm(Pm[:, 3], wa), sm(Pm[:, 1], wa)
    report(f"A: flat/spike smoothed wa={wa}", base_runs | ((pf > CFG["flat"]) | (ps > CFG["spike"])))
print("  (spike is a single-point event -- smoothing it should HURT; flatline is long)")
for wa in [3, 6, 12]:
    pf = sm(Pm[:, 3], wa)
    report(f"A': flatline only smoothed wa={wa}", base_runs | ((pf > CFG["flat"]) | (Pm[:, 1] > CFG["spike"])))

# ---------------- Card B: segment exclusivity + published duration priors -----
print("\n### Card B -- one type per segment (exclusivity) + published min duration")
def seg_type_filter(b, scale=1.0, use=("offset", "drift", "noise")):
    """Assign each run a single type by summed class evidence, then drop runs
    shorter than that type's published minimum duration."""
    out = b.copy(); dropped = 0
    for a, z in bounds:
        seg = out[a:z].copy(); Pl = Pm[a:z]
        for s0, e0 in runs(seg):
            m = Pl[s0:e0, 1:].sum(0)                 # exclusivity: total evidence per type
            t = CLS[1 + int(np.argmax(m))]
            if t in use and (e0 - s0) < DUR_MIN[t] * scale:
                seg[s0:e0] = False; dropped += 1
        out[a:z] = seg
    return out, dropped

for scale in [0.5, 0.75, 1.0]:
    b, d = seg_type_filter(base_runs, scale)
    report(f"B: type-min-duration scale={scale} (drop {d})", b | extra_raw)
b, d = seg_type_filter(base_runs, 1.0, use=("offset", "drift"))
report(f"B': offset/drift only (drop {d})", b | extra_raw)

# ---------------- Card C: duration prior used to EXTEND, not to drop ---------
# The detector is recall-limited (precision .944 / recall .827) and FNs are
# overwhelmingly offset/drift.  The published generative process says an offset
# segment lasts >= 48 steps and a drift >= 54.  So a run typed offset but only
# 20 steps long is not evidence of a false positive -- it is a TRUNCATED true
# segment.  Grow it to the published minimum instead of deleting it.
print("\n### Card C -- extend short runs to their published minimum duration")
def seg_extend(b, use=("offset", "drift"), cap=None, mode="both"):
    out = b.copy(); n_ext = 0; n_pts = 0
    for a, z in bounds:
        seg = out[a:z].copy(); Pl = Pm[a:z]; pa = SA[a:z]; L = len(seg)
        for s0, e0 in runs(seg):
            m = Pl[s0:e0, 1:].sum(0)
            t = CLS[1 + int(np.argmax(m))]
            if t not in use: continue
            need = DUR_MIN[t] - (e0 - s0)
            if need <= 0: continue
            if cap is not None: need = min(need, cap)
            if mode == "both":
                gl = gr = need // 2
                gr += need - gl - gr
            else:                       # grow toward the higher-evidence side
                lft = pa[max(0, s0 - need):s0].mean() if s0 > 0 else -1
                rgt = pa[e0:min(L, e0 + need)].mean() if e0 < L else -1
                gl, gr = (need, 0) if lft >= rgt else (0, need)
            ns, ne = max(0, s0 - gl), min(L, e0 + gr)
            n_pts += (ne - ns) - (e0 - s0); n_ext += 1
            seg[ns:ne] = True
        out[a:z] = seg
    return out, n_ext, n_pts

for mode in ["both", "side"]:
    for use in [("offset", "drift"), ("offset", "drift", "noise")]:
        b, ne, npts = seg_extend(base_runs, use, mode=mode)
        report(f"C: extend {'+'.join(use)[:18]} {mode} (n={ne},+{npts}pt)", b | extra_raw)

print("\n### Card C2 -- type-conditional gap closing (offset/drift segments are long)")
def seg_close(b, gap, use=("offset", "drift")):
    out = b.copy(); nc = 0
    for a, z in bounds:
        seg = out[a:z].copy(); Pl = Pm[a:z]
        rr = runs(seg)
        for i in range(len(rr) - 1):
            e0, s1 = rr[i][1], rr[i + 1][0]
            if s1 - e0 > gap: continue
            m = Pl[rr[i][0]:rr[i + 1][1], 1:].sum(0)
            if CLS[1 + int(np.argmax(m))] in use:
                seg[e0:s1] = True; nc += 1
        out[a:z] = seg
    return out, nc

for gap in [48, 72, 108, 144]:
    b, nc = seg_close(base_runs, gap)
    report(f"C2: close gap<={gap} for offset/drift (n={nc})", b | extra_raw)

# ---------------- Card D: the sum constraint used as a coarsening ------------
# offset and drift are mutually exclusive classes, so P(offset)+P(drift) is
# exactly the probability of the union event "slow anomaly".  93% of the false
# negatives live in that union, and both member classes have a published minimum
# duration of ~48-54 steps -- so this channel may be smoothed over a window
# matched to that duration and thresholded on its own, then OR-ed in like the
# existing flatline/spike channels.  The window and the min length come from the
# problem statement, not from a fit.
print("\n### Card D -- P(offset)+P(drift) union channel, smoothed over 48 steps")
p_od = Pm[:, 4] + Pm[:, 5]
for wa in [24, 48, 72]:
    sod = sm(p_od, wa)
    for th in [0.3, 0.4, 0.5, 0.6]:
        ch = np.zeros(len(sod), bool)
        for a, z in bounds:
            seg = sod[a:z] > th; o = np.zeros(len(seg), bool)
            for s0, e0 in runs(seg):
                if e0 - s0 >= 48: o[s0:e0] = True
            ch[a:z] = o
        report(f"D: p_od wa={wa} th={th} (+{int((ch & ~BASE).sum())}pt)", BASE | ch)
