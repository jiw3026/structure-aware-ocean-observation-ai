# 검증과 재현성 설계

## 공통 원칙

이 프로젝트에서는 leaderboard 점수를 직접 최적화하기보다 **실제 평가 상황을 validation 안에서 먼저 재현하는 것**을 우선했다.

### P1
정점·연도 단위 OOF로 새로운 station-year 조합에 대한 일반화를 평가했다. synthetic augmentation은 training path에서만 사용했고, 최종 temporal post-processing도 OOF 결과를 기준으로 선택했다.

### P2
10분 간격 자료의 강한 자기상관 때문에 random split을 사용하지 않고 block validation을 사용했다. Layer 5 관측 여부에 따라 Case A/B를 분리해 실제 missingness structure를 검증에 반영했다.

### P3
Train을 Test와 동일한 48시간/289-step 형태로 재구성했다. 6개 time block과 78시간 purge를 사용해 validation target과 주변 context가 겹치지 않도록 했다.

## Exact replay와 retraining을 구분한 이유

저장된 LightGBM booster를 이용한 prediction replay는 원래 제출 CSV와 byte-level MD5 비교가 가능하다. 반면 동일 seed로 다시 학습하더라도 라이브러리/환경 차이로 tree가 달라질 수 있으므로 “동일 방법 재학습”과 “최종 제출 exact replay”를 구분한다.

## Public GitHub 정책

- source/config/log: 공개 가능 범위에서 repo에 포함
- raw competition data: 제외
- large booster binaries: 일반 Git history에서 제외
- exact replay artifacts: 필요 시 GitHub Release로 별도 공개
