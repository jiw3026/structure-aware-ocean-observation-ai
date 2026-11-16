# P1 · 수온 자동 품질관리

## 문제
Spike/noise/flatline과 달리 offset/drift는 값이 정상 범위에 남아 있을 수 있어 단순 threshold로 탐지하기 어렵다.

## 핵심 EDA
- normal median |Δtemp|: 0.032
- offset: 0.022 (35 independent segments)
- drift: 0.035 (32 independent segments)

## 최종 접근
1. 유형별 feature engineering
2. 6-class LightGBM
3. 공개 생성 규칙을 재현한 synthetic anomaly augmentation
4. salinity / cross-depth / time context 기반 reconstruction residual
5. hysteresis + morphology temporal post-processing

## Stage-wise OOF F1
`0.548 → 0.861 → 0.882 → 0.892 → 0.901`

## Final source path
See [`../CODE_MAP.md`](../CODE_MAP.md) and [`../repro/q1/README.md`](../repro/q1/README.md).

## Reproducibility
Verified final submission MD5: `1e1df5a2080fa3f0a38b2b819a640b8f`
