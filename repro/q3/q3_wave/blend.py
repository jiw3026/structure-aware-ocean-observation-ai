import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, pandas as pd, json
from scipy.optimize import nnls
LEADS = [3, 6, 9, 12, 18, 24]
ds = pd.read_parquet(_W + "/train_ds.parquet")
EVAL = (ds.hs0 >= 1.5).to_numpy()
hs0 = ds.hs0.to_numpy()
tags = ["A_delta", "B_smooth", "D_tuned", "C_log", "analog"]
P = {t: np.load(_W + f"/oof_{t}.npy") for t in tags}

def rmse(e):
    return float(np.sqrt((e**2).mean()))

W = {}
tot = []
for j, L in enumerate(LEADS):
    y = ds[f"y{L}"].to_numpy()[EVAL]
    X = np.stack([P[t][j][EVAL] for t in tags], 1)
    # add persistence as a candidate column
    X = np.concatenate([X, hs0[EVAL][:, None]], 1)
    w, _ = nnls(X, y)
    w = w / w.sum()
    p = X @ w
    b = (y - p).mean()
    W[L] = dict(w=w.tolist(), bias=float(b))
    e = p + b - y
    tot.append(e)
    simple = X[:, :3].mean(1) - y
    print(f"+{L:2d}h  blend {rmse(e):.4f}  eqmix(A,B,D) {rmse(simple):.4f}  best-single {min(rmse(P[t][j][EVAL]-y) for t in tags):.4f}  w={np.round(w,3)}")
print("OVERALL blend", rmse(np.concatenate(tot)))
json.dump({"tags": tags + ["persist"], "per_lead": {str(k): v for k, v in W.items()}},
          open(_W + "/blend_w.json", "w"), indent=1)
