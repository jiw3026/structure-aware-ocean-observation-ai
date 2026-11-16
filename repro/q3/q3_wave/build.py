import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, pandas as pd, sys
sys.path.insert(0, _W)
from feat import build_features, VARS
from numpy.lib.stride_tricks import sliding_window_view as swv

D = _W + "/P3_wave_forecast/"
LEADS = [3, 6, 9, 12, 18, 24]
HS_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0  # final leaderboard replay condition

print(f"[Q3] HS_MIN={HS_MIN} (expected final-replay train rows: 44141)", flush=True)
w = pd.read_csv(D + "train_wave.csv", parse_dates=["time"])
a = pd.read_csv(D + "train_atmos.csv", parse_dates=["time"])
df = pd.merge(a, w, on=["station", "time"], how="outer").sort_values(["station", "time"])

feats, meta, tgts = [], [], []
for st, g in df.groupby("station"):
    grid = pd.date_range(g.time.min(), g.time.max(), freq="10min")
    g = g.set_index("time").reindex(grid)
    T = len(grid)
    hs = g.hs.to_numpy()
    views = {v: swv(g[v].to_numpy().astype(float), 289) for v in VARS}
    lead_steps = [6 * L for L in LEADS]
    cand = np.arange(288, T - max(lead_steps) - 3)
    ok = ~np.isnan(hs[cand]) & (hs[cand] >= HS_MIN)
    for ls in lead_steps:
        ok &= ~np.isnan(hs[cand + ls])
    cand = cand[ok]
    if len(cand) == 0:
        continue
    mats = {v: views[v][cand - 288] for v in VARS}
    F = build_features(mats, np.full(len(cand), st))
    feats.append(F)
    meta.append(pd.DataFrame({"station": st, "t0": grid[cand], "hs0": hs[cand]}))
    tg = {}
    for L in LEADS:
        ls = 6 * L
        tg[f"y{L}"] = hs[cand + ls]
        tg[f"ys{L}"] = np.nanmean(np.stack([hs[cand + ls - 2], hs[cand + ls], hs[cand + ls + 2]]), axis=0)
    tgts.append(pd.DataFrame(tg))
    print(st, len(cand), flush=True)

X = pd.concat(feats, ignore_index=True)
M = pd.concat(meta, ignore_index=True)
Y = pd.concat(tgts, ignore_index=True)
out = pd.concat([M, Y, X.drop(columns=["station"])], axis=1)
out["station"] = M.station
out.to_parquet(_W + "/train_ds.parquet")
print(out.shape, out.t0.min(), out.t0.max())

# --- test cases ---
tc = pd.read_parquet(D + "test_context.parquet").sort_values(["case_id", "step_minute"])
cases = tc.case_id.unique()
assert (tc.groupby("case_id").size() == 289).all()
mats = {v: tc[v].to_numpy().reshape(len(cases), 289) for v in VARS}
stations = tc.groupby("case_id", sort=False).station.first().to_numpy()
FT = build_features(mats, stations)
FT.insert(0, "hs0", mats["hs"][:, -1])
FT.insert(0, "case_id", cases)
FT.to_parquet(_W + "/test_ds.parquet")
print(FT.shape, FT.hs0.isna().sum())
