# Structure-Aware AI for Reliable Ocean Observation

> **Reliable ocean AI begins with understanding the structure of the observations.**

This repository documents the source code, experiment lineage, and reproducibility notes for a three-task ocean-observation AI project developed for the **2026 Ocean Science AI × Big Data Competition**.

## 한국어 요약

이 저장소는 해양관측데이터의 신뢰성을 높이기 위해 수행한 세 과제의 **최종 소스코드, 실험 계보, 검증·재현성 기록**을 정리한 연구 아카이브입니다.

- **P1**: 정상 범위 안에서도 발생할 수 있는 수온 이상을 관계 붕괴로 탐지
- **P2**: Layer 5 관측 여부에 따라 문제를 분리하고 연직 프로파일 구조를 보존하며 복원
- **P3**: Test와 동일한 48시간 문맥을 재현하고 lead-wise ensemble로 유의파고 예측

세 과제를 관통한 결론은 단순했습니다. **더 복잡한 모델보다, 데이터가 가진 관계·연직·시간 구조를 먼저 정확히 반영했을 때 성능이 개선됐습니다.**

**Award:** Minister of Oceans and Fisheries Award  
**Team:** Nella (1-person team)

---

## Project at a glance

The three tasks looked different, but the strongest improvements came from the same design principle: **model the structure of the observation process before increasing model complexity.**

| Task | Structural view | Final headline result |
|---|---|---:|
| **P1 · Water-temperature anomaly QC** | temporal + salinity + cross-depth relationship breakdown | OOF F1 **0.548 → 0.901** |
| **P2 · Vertical temperature-profile reconstruction** | vertical profile + Layer-5 observability | A24 **0.996 → 0.476**, B24 **1.479 → 0.058** (representative validation blocks) |
| **P3 · Significant-wave-height forecasting** | 48 h relative-time context + lead-wise error diversity | CV RMSE **0.8157 → 0.6289 (-22.9%)** |

> P2 values above are representative validation-block results, not an official private leaderboard score.

---

## Repository map

```text
.
├─ docs/                         # readable technical notes / retrospective
├─ figures/                      # GitHub/poster figures (add as needed)
├─ poster/                       # conference-poster archive
├─ repro/
│  ├─ q1/                        # preserved Q1 source/config/run scripts
│  ├─ q2/                        # preserved Q2 source/config/run scripts
│  └─ q3/                        # preserved Q3 source/config/run scripts
├─ CODE_MAP.md                   # which files actually define the final pipelines
├─ REPRODUCIBILITY.md            # exact-replay policy and MD5 provenance
└─ DATA_POLICY.md                # why competition raw data are not redistributed
```

---

## Technical write-ups

### Korean
- [기술 회고: 복잡한 모델보다 데이터 구조](docs/technical-retrospective-ko.md)
- [P1 · 수온 이상 탐지](docs/p1-anomaly-detection-ko.md)
- [P2 · 연직 수온 프로파일 복원](docs/p2-profile-reconstruction-ko.md)
- [P3 · 유의파고 단기 예측](docs/p3-wave-forecasting-ko.md)
- [검증·재현성 설계](docs/validation-reproducibility-ko.md)

### Original experiment notes
The original archived approach notes and run logs are preserved inside each `repro/q*/` directory.

---

## Exact-replay status

The recovered private reproducibility packages were previously verified on **Windows + WSL2(Ubuntu)** from organizer-provided raw data to final submission output.

| Task | Verified submission MD5 | Saved models |
|---|---|---:|
| Q1 | `1e1df5a2080fa3f0a38b2b819a640b8f` | 2 boosters |
| Q2 | `6e03749165cbb0b4afed30ddb9b9ba82` | 42 boosters |
| Q3 | `74484a49e0b1dcd75b1ec3ead997d289` | 72 boosters |

Large model binaries and competition raw data are **not committed to the main Git repository**. The original private repro packages should be retained locally. Model artifacts can later be published as GitHub Release assets if redistribution is appropriate.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for details.

---

## Quick start (source inspection)

Each task retains its original package layout and per-task `README.md` / `requirements.txt`.

```bash
cd repro/q1   # or q2 / q3
cat README.md
```

For exact prediction replay, restore the corresponding organizer data and archived model artifacts first, then follow the per-task README.

---

## Poster

A 90 cm × 120 cm poster based on this project was presented at the **2026 Fall Meeting of the Korean Society of Oceanography** (student poster session).

[Poster PDF (Korean)](poster/KSO2026_ocean_observation_AI_poster.pdf)

The poster contains summary figures and metrics only; the competition-provided raw data are not included (see [`DATA_POLICY.md`](DATA_POLICY.md)).

---

## Data & license note

Competition-provided raw data are intentionally excluded unless redistribution rights are explicitly confirmed. This repository currently has **no open-source license**, so no redistribution/reuse permission is granted beyond what copyright law otherwise allows.
