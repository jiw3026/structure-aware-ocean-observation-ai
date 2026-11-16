import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
"""P1 second stage: candidate segments -> segment-level classifier (integrates weak evidence).
Usage: python seg2.py oof      # build candidates + CV on OOF probabilities
       python seg2.py test     # apply to test probabilities and write submission
"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings, sys, json
warnings.filterwarnings("ignore")
P = _W + "/"
COLS = ["temp", "scale7d", "rec_r", "rec_z", "rec_zm12h", "rec_slope24h", "dev_out", "zdev_out_m12h",
        "ts_resid_z12h", "xl_zdev", "xl_dev12h", "z_d1", "stdr_1h", "sdd_1h", "stdr_12h",
        "rep_len", "eqfrac36", "zstep_12h", "zslope_24h", "psal", "layer", "month"]
HI, LO, CG, ML = 0.30, 0.06, 24, 6      # generous candidate generation


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def build(mode):
    if mode == "oof":
        F = pd.read_parquet(P + "ftr.parquet", columns=COLS + ["station", "year", "time", "label"])
        Pm = np.load(P + "oof_proba2.npy")
    else:
        F = pd.read_parquet(P + "fte.parquet", columns=COLS + ["station", "year", "time"])
        F["label"] = 0
        Pm = np.load(P + "test_proba.npy")
    F["sid"] = F.station + "_" + F.year.astype(str) + "_" + F.layer.astype(str)
    order = np.lexsort((F.time.values, F.sid.values))
    F = F.iloc[order].reset_index(drop=True)
    Pm = Pm[order]
    bounds = []
    st = 0
    for sid, g in F.groupby("sid", sort=False):
        bounds.append((sid, st, st + len(g))); st += len(g)
    return F, Pm, bounds


def smooth(v, w, bounds):
    s = pd.Series(v); out = np.empty_like(v)
    for _, a, z in bounds:
        out[a:z] = s.iloc[a:z].rolling(w, center=True, min_periods=1).mean().to_numpy()
    return out


def candidates(sa, bounds):
    cand = []
    for sid, a, z in bounds:
        seg = sa[a:z]
        b = np.zeros(len(seg), bool)
        for s0, e0 in runs(seg > LO):
            if (seg[s0:e0] > HI).any():
                b[s0:e0] = True
        for s0, e0 in runs(~b):                      # close gaps
            if e0 - s0 <= CG and s0 > 0 and e0 < len(b):
                b[s0:e0] = True
        for s0, e0 in runs(b):
            if e0 - s0 >= ML:
                cand.append((sid, a, a + s0, a + e0))
    return cand


def segfeat(F, Pm, sa, cand):
    A = {c: F[c].to_numpy(np.float64) for c in COLS if c in F.columns}
    temp, sc = A["temp"], A["scale7d"]
    lab = F.label.to_numpy()
    stcode = F.station.astype("category").cat.codes.to_numpy()
    rows = []
    for sid, a0, s, e in cand:
        n = e - s
        sl = slice(s, e)
        pb = slice(max(a0, s - 36), s); pa = slice(e, e + 36)
        pb2 = slice(max(a0, s - 144), s); pa2 = slice(e, e + 144)
        ti = temp[sl]
        scale = np.nanmedian(sc[sl]) + 1e-6
        mb = np.nanmean(temp[pb]) if pb.stop > pb.start else np.nan
        ma = np.nanmean(temp[pa]) if pa.stop > pa.start else np.nan
        mb2 = np.nanmean(temp[pb2]) if pb2.stop > pb2.start else np.nan
        ma2 = np.nanmean(temp[pa2]) if pa2.stop > pa2.start else np.nan
        ctx = np.nanmean([mb, ma]); ctx2 = np.nanmean([mb2, ma2])
        mi, sdi = np.nanmean(ti), np.nanstd(ti) + 1e-9
        delta = mi - ctx
        neff = max(1.0, n / 36.0)
        x = np.arange(n, dtype=np.float64)
        xc = x - x.mean()
        slope = (xc * (ti - mi)).sum() / max(1e-9, (xc ** 2).sum())
        r2 = 1 - ((ti - (mi + slope * xc)) ** 2).sum() / max(1e-9, ((ti - mi) ** 2).sum())
        d = dict(
            n=n, logn=np.log1p(n),
            sa_mean=sa[sl].mean(), sa_max=sa[sl].max(), sa_min=sa[sl].min(),
            sa_q75=np.quantile(sa[sl], 0.75), frac_hi=(sa[sl] > 0.5).mean(),
            p_off=Pm[sl, 4].mean(), p_dr=Pm[sl, 5].mean(), p_no=Pm[sl, 2].mean(),
            p_fl=Pm[sl, 3].mean(), p_sp=Pm[sl, 1].max(), p_offmax=Pm[sl, 4].max(), p_drmax=Pm[sl, 5].max(),
            delta=delta, delta_n=delta / scale, absdelta_n=abs(delta) / scale,
            delta2_n=(mi - ctx2) / scale, jump_asym=(mb - ma) / scale if np.isfinite(mb + ma) else np.nan,
            tstat=delta / (sdi / np.sqrt(neff)), sd_ratio=sdi / scale,
            step_start=(np.nanmean(ti[:6]) - mb) / scale, step_end=(ma - np.nanmean(ti[-6:])) / scale,
            slope_tot=slope * n / scale, r2=r2, scale=scale,
            rec_mean=np.nanmean(A["rec_r"][sl]) / scale, rec_abs=np.nanmean(np.abs(A["rec_r"][sl])) / scale,
            rec_pos=float(np.nanmean(A["rec_r"][sl] > 0)),
            rec_ctx=(np.nanmean(A["rec_r"][sl]) - np.nanmean(np.concatenate([A["rec_r"][pb], A["rec_r"][pa]]))) / scale,
            rec_zm=np.nanmean(A["rec_zm12h"][sl]), rec_zmax=np.nanmax(np.abs(A["rec_zm12h"][sl])),
            rec_sl=np.nanmean(A["rec_slope24h"][sl]),
            devout=np.nanmean(A["dev_out"][sl]) / scale, zdevout=np.nanmean(A["zdev_out_m12h"][sl]),
            ts_z=np.nanmean(A["ts_resid_z12h"][sl]), ts_absz=np.nanmax(np.abs(A["ts_resid_z12h"][sl])),
            xl_z=np.nanmean(A["xl_zdev"][sl]), xl_d=np.nanmean(A["xl_dev12h"][sl]),
            zd1=np.nanmax(np.abs(A["z_d1"][sl])), stdr1=np.nanmean(A["stdr_1h"][sl]),
            sdd1=np.nanmean(A["sdd_1h"][sl]), stdr12=np.nanmean(A["stdr_12h"][sl]),
            replen=np.nanmax(A["rep_len"][sl]), eqf=np.nanmean(A["eqfrac36"][sl]),
            zstep=np.nanmax(np.abs(A["zstep_12h"][sl])), zslope=np.nanmax(np.abs(A["zslope_24h"][sl])),
            layer=A["layer"][s], month=A["month"][s], st=stcode[s],
            s=s, e=e, y=float(lab[sl].mean()),
        )
        rows.append(d)
    return pd.DataFrame(rows)


PAR = dict(objective="binary", learning_rate=0.04, num_leaves=31, min_data_in_leaf=20,
           feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3.0,
           verbose=-1, num_threads=2)
FDROP = ["s", "e", "y", "grp"]


def f1_point(pred, y):
    tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = ((~pred) & (y == 1)).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


if __name__ == "__main__":
    mode = sys.argv[1]
    F, Pm, bounds = build(mode)
    sa = smooth(1 - Pm[:, 0], 12, bounds)
    cand = candidates(sa, bounds)
    print("candidates", len(cand), flush=True)
    S = segfeat(F, Pm, sa, cand)
    S["grp"] = [f"{F.station.iloc[s]}_{F.year.iloc[s]}" for s in S.s]
    ylab = F.label.to_numpy()
    print("candidate coverage of positives:",
          round(sum(ylab[a:b].sum() for _, _, a, b in cand) / max(1, ylab.sum()), 4),
          "cand rows frac", round(sum(b - a for _, _, a, b in cand) / len(F), 4), flush=True)
    S.to_parquet(P + f"seg_{mode}.parquet")
    FEA = [c for c in S.columns if c not in FDROP]
    if mode == "oof":
        yseg = (S.y > 0.5).astype(int)
        print("segments", len(S), "positive", int(yseg.sum()))
        oof = np.zeros(len(S))
        for g in S.grp.unique():
            tr = S.grp != g; va = ~tr
            m = lgb.train({**PAR, "seed": 0}, lgb.Dataset(S.loc[tr, FEA], yseg[tr]), num_boost_round=400)
            oof[va.to_numpy()] = m.predict(S.loc[va, FEA])
        np.save(P + "seg_oof.npy", oof)
        # pointwise evaluation
        base = np.zeros(len(F), bool)
        best = None
        for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            pred = np.zeros(len(F), bool)
            for i, (sid, a0, s, e) in enumerate(cand):
                if oof[i] > thr:
                    pred[s:e] = True
            pred |= (Pm[:, 3] > 0.5) | (Pm[:, 1] > 0.3)
            f = f1_point(pred, ylab)
            print(f"  thr {thr}: pointwise F1 {f:.6f} pos {pred.mean():.4f}", flush=True)
            if best is None or f > best[1]:
                best = (thr, f)
        print("best", best)
        json.dump({"thr": best[0], "f1": best[1]}, open(P + "seg_cfg.json", "w"))
        # per-type recall at best thr
        pred = np.zeros(len(F), bool)
        for i, (sid, a0, s, e) in enumerate(cand):
            if oof[i] > best[0]:
                pred[s:e] = True
        pred |= (Pm[:, 3] > 0.5) | (Pm[:, 1] > 0.3)
        at = pd.read_parquet(P + "ftr.parquet", columns=["atype", "station", "year", "layer", "time"])
        at["sid"] = at.station + "_" + at.year.astype(str) + "_" + at.layer.astype(str)
        at = at.iloc[np.lexsort((at.time.values, at.sid.values))].reset_index(drop=True)
        print(pd.DataFrame({"at": at.atype.fillna("none"), "p": pred}).groupby("at").p.agg(["size", "mean"])
              .sort_values("size", ascending=False).head(8).to_string())
