# P2 · 연직 수온 프로파일 복원

## 문제 구조
- Case A (~71%): Layer 5 observed
- Case B (~29%): Layer 5 missing

두 case의 lower anchor와 보간 폭이 달라 동일한 복원 문제로 취급하지 않았다.

## Final prediction components
- PCHIP-based reference profile
- per-layer residual model
- unified depth-parameterized residual model
- shape-ratio model
- thermocline features
- bracket clipping + PAVA (`iso_post`)

## Final weights
- Case A: `0.25 sep + 0.25 unified + 0.50 ratio`
- Case B: `0.00 sep + 0.00 unified + 1.00 ratio`

## Important negative result
Layer-5 two-stage imputation was tested but dropped from the final `predict2b.py` path because its pseudo-observation error hurt the strongly stratified analogue block.

## Representative validation
- A24: ~`0.996 → 0.476`
- B24: `1.479 → 0.058`

These are representative validation-block values, not an official private leaderboard score.

## Reproducibility
Verified final submission MD5: `6e03749165cbb0b4afed30ddb9b9ba82`
