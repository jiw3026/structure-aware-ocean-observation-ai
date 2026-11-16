# Q2 재현 버전 요약

- 기준 제출 MD5: `6e03749165cbb0b4afed30ddb9b9ba82`
- `repro_package_v9`의 `predict2b.py` 단계.
- Case A sep/uni/ratio = 0.25/0.25/0.50.
- Case B = 순수 ratio(0/0/1), Layer-5 2단계 대체 미사용.
- tanh 수온약층 특징 + 저장된 42개 booster 사용.
- `logs/q2/p2b.log`의 fingerprint(전체 0.0389℃, A 0.0261℃, B 0.0727℃)와 기준 제출이 일치.
- 이후 kNN analog/depth smoothing은 기준 제출에 미포함.
