"""Shared feature extraction: operates on (n, 289) matrices on the 10-min grid,
identical code path for train windows and test_context cases."""
import numpy as np
import pandas as pd

VARS = ["hs", "tp", "hmax", "wvdir", "wspd", "gust", "wdir", "airt", "relh", "caph"]
STEPS = np.arange(-2880, 10, 10)  # 289
G = 9.81


def _last_valid(M):
    """last non-nan along axis=1"""
    n, T = M.shape
    idx = np.where(~np.isnan(M), np.arange(T)[None, :], -1)
    j = idx.max(axis=1)
    out = np.full(n, np.nan)
    ok = j >= 0
    out[ok] = M[np.arange(n)[ok], j[ok]]
    return out


def _tail(M, hours):
    k = int(hours * 6)
    return M[:, -k:]


def _nan(f, M, hours):
    with np.errstate(all="ignore"):
        return f(_tail(M, hours), axis=1)


def _slope(M, hours):
    """least-squares slope per hour over the last `hours`, nan-tolerant."""
    W = _tail(M, hours).astype(float)
    t = np.arange(W.shape[1]) / 6.0
    m = ~np.isnan(W)
    n = m.sum(1)
    X = np.where(m, t[None, :], 0.0)
    Y = np.where(m, W, 0.0)
    sx, sy = X.sum(1), Y.sum(1)
    sxx = (X * X).sum(1)
    sxy = (X * Y).sum(1)
    den = n * sxx - sx**2
    out = np.full(len(W), np.nan)
    ok = (n >= 3) & (den > 1e-9)
    out[ok] = (n[ok] * sxy[ok] - sx[ok] * sy[ok]) / den[ok]
    return out


def _circ(M, hours):
    """circular mean (deg) of tail"""
    W = np.deg2rad(_tail(M, hours))
    with np.errstate(all="ignore"):
        s = np.nanmean(np.sin(W), axis=1)
        c = np.nanmean(np.cos(W), axis=1)
    return s, c


def build_features(mats, station):
    """mats: dict var -> (n,289) array. station: (n,) array of station names."""
    f = {}
    nm = np.nanmean
    nx = np.nanmax
    nn = np.nanmin
    ns = np.nanstd

    for v in ["hs", "tp", "hmax", "wspd", "gust", "caph", "airt", "relh"]:
        M = mats[v]
        f[f"{v}_last"] = _last_valid(M)
        for h in [1, 3, 6, 12, 24, 48]:
            f[f"{v}_m{h}"] = _nan(nm, M, h)
        for h in [3, 6, 12, 24]:
            f[f"{v}_sd{h}"] = _nan(ns, M, h)
        for h in [6, 12, 24, 48]:
            f[f"{v}_max{h}"] = _nan(nx, M, h)
            f[f"{v}_min{h}"] = _nan(nn, M, h)
        for h in [2, 3, 6, 12, 24]:
            f[f"{v}_sl{h}"] = _slope(M, h)
        # momentum: recent mean minus older mean
        f[f"{v}_d3_6"] = f[f"{v}_m3"] - _nan(nm, M[:, :-18], 3)
        f[f"{v}_d6_12"] = f[f"{v}_m6"] - _nan(nm, M[:, :-36], 6)
        f[f"{v}_d12_24"] = f[f"{v}_m12"] - _nan(nm, M[:, :-72], 12)
        f[f"{v}_rng48"] = f[f"{v}_max48"] - f[f"{v}_min48"]

    # raw lags on the exact wave grid
    for v in ["hs", "tp", "wspd", "caph", "hmax"]:
        M = mats[v]
        for h in [1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48]:
            col = M[:, -1 - 6 * h] if 6 * h < M.shape[1] else M[:, 0]
            if np.isnan(col).mean() > 0.4:  # 10-min rows without wave obs
                col = np.nanmean(M[:, max(0, M.shape[1] - 1 - 6 * h - 1):M.shape[1] - 6 * h + 1], axis=1)
            f[f"{v}_lag{h}"] = col
        f[f"{v}_dlag3"] = f[f"{v}_last"] - f[f"{v}_lag3"]
        f[f"{v}_dlag6"] = f[f"{v}_last"] - f[f"{v}_lag6"]
        f[f"{v}_dlag12"] = f[f"{v}_last"] - f[f"{v}_lag12"]
        f[f"{v}_dlag24"] = f[f"{v}_last"] - f[f"{v}_lag24"]

    # position of last value within its 24h/48h range
    for v in ["hs", "wspd"]:
        for h in [12, 24, 48]:
            rng = f[f"{v}_max{h}"] - f[f"{v}_min{h}"]
            f[f"{v}_pos{h}"] = np.where(rng > 1e-6, (f[f"{v}_last"] - f[f"{v}_min{h}"]) / np.maximum(rng, 1e-6), 0.5)
        f[f"{v}_argmax24"] = np.nanargmax(np.nan_to_num(_tail(mats[v], 24), nan=-1e9), axis=1) / 6.0
        f[f"{v}_argmin24"] = np.nanargmin(np.nan_to_num(_tail(mats[v], 24), nan=1e9), axis=1) / 6.0

    # directions
    for v in ["wvdir", "wdir"]:
        for h in [1, 3, 6, 12, 24]:
            s, c = _circ(mats[v], h)
            f[f"{v}_sin{h}"] = s
            f[f"{v}_cos{h}"] = c
        s1, c1 = _circ(mats[v], 3)
        s2, c2 = _circ(mats[v], 24)
        f[f"{v}_turn"] = np.arctan2(s1 * c2 - c1 * s2, c1 * c2 + s1 * s2)

    # wind-wave alignment
    sv, cv = _circ(mats["wvdir"], 3)
    sw, cw = _circ(mats["wdir"], 3)
    f["align"] = sv * sw + cv * cw

    hs = f["hs_last"]
    tp = f["tp_last"]
    ws = f["wspd_m3"]
    ws1 = f["wspd_m1"]
    # fully developed sea estimate & wave-age diagnostics
    f["hs_eq"] = 0.0248 * ws**2
    f["hs_eq1"] = 0.0248 * ws1**2
    f["hs_eq6"] = 0.0248 * f["wspd_m6"] ** 2
    f["hs_gap"] = f["hs_eq"] - hs
    f["hs_gap1"] = f["hs_eq1"] - hs
    f["hs_ratio_eq"] = hs / np.maximum(f["hs_eq"], 1e-3)
    f["wave_age"] = G * tp / (2 * np.pi * np.maximum(ws, 0.5))
    f["steep"] = hs / np.maximum(tp**2, 1e-3)
    f["hmax_ratio"] = f["hmax_last"] / np.maximum(hs, 1e-3)
    f["energy"] = hs**2 * tp
    f["gustf"] = f["gust_m3"] / np.maximum(ws, 0.5)
    f["swell_flag"] = (tp > 8) & (ws < 6)
    f["u2_sl6"] = _slope(mats["wspd"] ** 2, 6)
    f["u2_sl12"] = _slope(mats["wspd"] ** 2, 12)
    f["u2_d3_6"] = f["wspd_m3"] ** 2 - _nan(nm, mats["wspd"][:, :-18] ** 2, 3)
    f["caph_t3"] = f["caph_last"] - f["caph_m3"]
    f["caph_t6"] = f["caph_last"] - f["caph_m6"]
    f["caph_t12"] = f["caph_last"] - f["caph_m12"]
    f["caph_t24"] = f["caph_last"] - f["caph_m24"]
    f["hs_rel_m24"] = hs - f["hs_m24"]
    f["hs_rel_m48"] = hs - f["hs_m48"]
    f["hs_frac_max48"] = hs / np.maximum(f["hs_max48"], 1e-3)
    f["hs_valid_frac"] = (~np.isnan(mats["hs"])).mean(1)
    f["ws_valid_frac"] = (~np.isnan(mats["wspd"])).mean(1)

    df = pd.DataFrame(f)
    df["station"] = pd.Categorical(station, categories=["G-ORS", "I-ORS", "S-ORS"])
    return df
