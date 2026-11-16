# Final Code Map

This file distinguishes the **final verified submission path** from exploratory / rejected experiments.

## Q1 · Water-temperature anomaly detection

### Exact prediction path
`run_all.sh` → `q1_anomaly/build1.py` → `q1_anomaly/final1m.py` (`LOAD_MODELS=1`) → post-processing with `configs/q1/post_cfg4.json`

### Final components
- `feats.py` — feature construction, including relationship / reconstruction signals
- `build1.py` — train/test feature build
- `final1m.py` — 2-seed 6-class LightGBM inference + final temporal post-processing
- `post_cfg4.json` — final post-processing configuration
- `aug.py`, `train2m.py` — training / synthetic augmentation path

### Exploratory / non-final files retained for provenance
`seg2.py`, `post5.py`, `post6.py`, `q1_constraint.py` and related logs.

Final submission MD5: `1e1df5a2080fa3f0a38b2b819a640b8f`

---

## Q2 · Vertical temperature-profile reconstruction

### Exact prediction path
`run_all.sh` → `q2_profile/build2.py` → `q2_profile/predict2b.py`

### Final components
- Case A: `0.25 × per-layer residual + 0.25 × unified residual + 0.50 × shape-ratio`
- Case B: **pure shape-ratio (`0/0/1`)** in the final prediction script
- `tanh_feat.py` — thermocline features
- `exp2.py::iso_post` — bracket clipping + monotonic PAVA post-processing
- 42 saved LightGBM boosters in the private repro package

### Important lineage note
The earlier 2-stage Layer-5 imputation was tested but **dropped** from the final `predict2b.py` path. `final2b.py` documents why. PAVA/bracket physical post-processing, however, **remains in the final prediction path** through `iso_post`.

Final submission MD5: `6e03749165cbb0b4afed30ddb9b9ba82`

---

## Q3 · Significant-wave-height forecasting

### Exact prediction path
`run_all.sh` → `q3_wave/build.py 1.0` → shape checks → `q3_wave/final.py`

### Critical fixed condition
- `HS_MIN = 1.0`
- expected train dataset shape: `(44141, 371)`
- expected test dataset shape: `(200, 359)`

### Final components
- 4 LightGBM variants × 6 lead times × 3 seeds = **72 boosters**
- analog kNN
- persistence
- lead-wise NNLS weights + bias correction (`configs/q3/blend_w.json`)

Final submission MD5: `74484a49e0b1dcd75b1ec3ead997d289`
