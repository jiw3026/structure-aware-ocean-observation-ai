# P3 · 유의파고 단기 예측

## 문제 정의
미래 기상장이 주어지지 않으므로 문제를 **48시간 관측 궤적 → 향후 24시간 파고 진화**로 정의했다.

## Train/Test structure matching
- Test context: 289 rows at a 10-minute grid (= 48 h + current point)
- Train examples reconstructed into the same shape
- same feature builder used for Train/Test
- final replay condition: `HS_MIN=1.0`

## Validation
- 6 time-block CV
- 78 h purge around validation boundaries
- evaluation focused on test-like high-wave subset

## Final ensemble
- A_delta
- B_smooth
- C_log
- D_tuned
- analog kNN
- persistence
- lead-wise NNLS weights + bias correction

## CV
- persistence: `0.8157`
- final ensemble: **`0.6289`**
- relative reduction: **22.9%**

Lead-wise blend / persistence:
- +3h: 0.402 / 0.470
- +6h: 0.505 / 0.626
- +9h: 0.569 / 0.717
- +12h: 0.627 / 0.792
- +18h: 0.756 / 1.001
- +24h: 0.817 / 1.112

## Exact-replay model bundle
72 LightGBM boosters are present in the archived private repro package but intentionally not committed to normal Git history.

Verified final submission MD5: `74484a49e0b1dcd75b1ec3ead997d289`
