"""Parametric thermocline features for Q2.

The vertical temperature profile of a stratified water column is well described
by a four-parameter tanh:

    T(d) = t_mix - (dT/2) * (1 + tanh((d - h) / delta))

with t_mix the mixed-layer temperature, dT the total drop, h the thermocline
centre depth and delta its thickness.  For a fixed (h, delta) the model is
linear in (t_mix, dT), so a coarse grid over (h, delta) with a closed-form
least-squares solve gives an exact fit per timestamp at negligible cost.

Why this helps where PCHIP does not: PCHIP is a purely geometric interpolant of
the open layers, so between 4.19 m and 19.59 m it has no information about where
the thermocline actually sits.  The fitted h and delta carry that information
from the *deep* layers (30/39/49 m), which are always available, and the
predicted value at each target depth is a physically-shaped second anchor.
"""
import numpy as np
import pandas as pd

ND = {1: 4.19, 2: 7.04, 3: 9.44, 4: 14.74, 5: 19.59, 6: 30.68, 7: 39.45, 8: 49.35}
TGT = [2, 3, 4]
H_GRID = np.array([5., 7., 9., 11., 13., 15., 18., 21., 25., 30., 35., 42.])
DELTA_GRID = np.array([1.5, 3., 5., 8., 12., 18., 30.])


def tanh_profile(t_mix, dT, h, delta, d):
    return t_mix - (dT / 2.0) * (1.0 + np.tanh((d - h) / np.maximum(delta, 0.5)))


def fit_tanh_grid(D, T):
    """D, T: (n, k) actual depths and temperatures of the open layers.
    Returns (n, 5): t_mix, dT, h, delta, rms."""
    n = D.shape[0]
    out = np.full((n, 5), np.nan)
    valid = np.isfinite(T) & np.isfinite(D)
    nvalid = valid.sum(axis=1)
    rows = np.where(nvalid >= 4)[0]
    if len(rows) == 0:
        return out
    Dr, Tr, Vr = D[rows], T[rows], valid[rows]
    Dr = np.where(Vr, Dr, 0.0)
    Tr_f = np.where(Vr, Tr, 0.0)
    best_sse = np.full(len(rows), np.inf)
    best = np.zeros((len(rows), 4))
    a11 = Vr.sum(axis=1).astype(float)
    b1 = Tr_f.sum(axis=1)
    for h in H_GRID:
        for delta in DELTA_GRID:
            z = 1.0 + np.tanh((Dr - h) / delta)
            a12 = np.where(Vr, -z / 2.0, 0.0).sum(axis=1)
            a22 = np.where(Vr, (z / 2.0) ** 2, 0.0).sum(axis=1)
            b2 = np.where(Vr, -z / 2.0 * Tr_f, 0.0).sum(axis=1)
            det = a11 * a22 - a12 * a12
            det = np.where(np.abs(det) < 1e-9, np.nan, det)
            t_mix = (b1 * a22 - a12 * b2) / det
            dT = (a11 * b2 - a12 * b1) / det
            pred = t_mix[:, None] - (dT[:, None] / 2.0) * z
            sse = np.where(Vr, (pred - Tr_f) ** 2, 0.0).sum(axis=1)
            sse = np.where(np.isfinite(sse), sse, np.inf)
            better = sse < best_sse
            best_sse = np.where(better, sse, best_sse)
            cand = np.stack([t_mix, dT, np.full_like(t_mix, h),
                             np.full_like(t_mix, delta)], axis=1)
            best[better] = cand[better]
    out[rows, :4] = best
    out[rows, 4] = np.sqrt(best_sse / np.maximum(nvalid[rows], 1))
    return out


def add_tanh(W, open_layers, smooth=36):
    """Add th_* columns to a wide frame.  Uses the measured depth of each open
    layer when available (tide moves the array by ~1 m) and the nominal depth
    otherwise."""
    W = W.copy()
    T = W[[f"t{l}" for l in open_layers]].to_numpy(float)
    D = W[[f"d{l}" for l in open_layers]].to_numpy(float)
    nom = np.array([ND[l] for l in open_layers], float)
    D = np.where(np.isfinite(D), D, nom[None, :])
    th = fit_tanh_grid(D, T)
    names = ["tmix", "dT", "h", "delta", "rms"]
    for i, nm in enumerate(names):
        W[f"th_{nm}"] = th[:, i]
    for L in TGT:
        W[f"th_pred{L}"] = tanh_profile(th[:, 0], th[:, 1], th[:, 2], th[:, 3], ND[L])
    # the fitted parameters are noisy timestamp by timestamp; a centred rolling
    # median over `smooth` steps gives the model a stable thermocline state as
    # well as the instantaneous one
    for nm in ["h", "delta", "dT", "tmix"]:
        W[f"th_{nm}_sm"] = W[f"th_{nm}"].rolling(smooth, min_periods=6, center=True).median()
    W["th_h_dev"] = W["th_h"] - W["th_h_sm"]
    # where does each target depth sit relative to the thermocline?
    for L in TGT:
        W[f"th_z{L}"] = (ND[L] - W["th_h_sm"]) / W["th_delta_sm"].clip(lower=0.5)
    return W
