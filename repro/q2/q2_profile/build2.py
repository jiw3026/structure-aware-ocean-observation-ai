import os as _os
_W = _os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np
import feat2 as F

P = _W + "/"
W = F.load()
WB = W.copy()
for c in ["t5", "s5", "d5"]:
    WB[c] = np.nan

for name, X, opens in [("wide_A.parquet", W, F.OPEN), ("wide_B.parquet", WB, [1, 6, 7, 8])]:
    X = F.add_time(X)
    X = F.add_dyn(X)
    X = F.add_struct(X)
    X = F.add_ref(X, opens)
    X = X.copy()
    X.to_parquet(P + name)
    print(name, X.shape)
