import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, _W)
from feats import build

D = _W + "/P1_qc_anomaly/"
tr = pd.read_csv(D + "train.csv", parse_dates=["time"])
te = pd.read_csv(D + "test.csv", parse_dates=["time"])
Ftr = build(tr, True)
print("train feats", Ftr.shape, Ftr.label.mean())
Ftr.to_parquet(_W + "/ftr.parquet")
Fte = build(te, False)
print("test feats", Fte.shape)
Fte.to_parquet(_W + "/fte.parquet")
# key integrity
key = ["station", "year", "layer", "time"]
sub = pd.read_csv(D + "sample_submission.csv", parse_dates=["time"])
m = sub[key].merge(Fte[key].assign(ok=1), on=key, how="left")
print("test key coverage", m.ok.notna().mean(), len(sub), len(Fte))
