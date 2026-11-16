# Q3 재현 패키지 — 유의파고 단기 예측

## 한 줄 요약
과거 48시간의 파랑·기상 시계열에서 약 350개의 요약·추세·물리 특징을 구성하고, 4개 LightGBM 변형과 analog kNN, persistence를 리드별 NNLS 가중치와 bias correction으로 결합한 단기 유의파고 예측 모델입니다.

## 재현 결과
이 패키지는 **Windows + WSL2(Ubuntu)** 환경에서 주최측 원본 Q3 데이터부터 실제 실행하여 최종 제출 파일과 **바이트 단위로 동일한 결과**가 생성되는 것을 확인했습니다.

```text
EXPECTED : 74484a49e0b1dcd75b1ec3ead997d289
GENERATED: 74484a49e0b1dcd75b1ec3ead997d289
[PASS] submission_q3.csv md5=74484a49e0b1dcd75b1ec3ead997d289
```

재현 시 핵심 고정 조건은 **`HS_MIN=1.0`**입니다. 공식 원데이터에서 이 조건으로 특징을 생성하면 다음 shape이 확인됩니다.

```text
train_ds = (44141, 371)
test_ds  = (200, 359)
```

`run_all.sh`에서 이 값을 명시적으로 고정하고, shape까지 검사하도록 구성했습니다.

## 1. 실행 환경
- Windows 10/11: **WSL2(Ubuntu) 기준 검증 완료**
- Python: **3.14.3**
- GPU: 불필요
- LightGBM inference thread 환경: `OMP_NUM_THREADS=2`

고정 Python 패키지 버전은 `requirements.txt`에 있습니다.

```text
lightgbm==4.7.0
numpy==2.5.2
pandas==3.0.5
pyarrow==25.0.1
scipy==1.18.1
scikit-learn==1.9.0
```

## 2. Windows에서 최초 1회 환경 준비
PowerShell에서 WSL2/Ubuntu를 설치한 뒤 Ubuntu 터미널에서 실행합니다.

WSL2가 설치되어 있지 않은 경우 PowerShell(관리자)에서:

```powershell
wsl --install -d Ubuntu
```

재부팅 후 Ubuntu/WSL 터미널에서:

```bash
sudo apt update
sudo apt install -y curl libgomp1
curl -LsSf https://astral.sh/uv/install.sh | sh

$HOME/.local/bin/uv python install 3.14.3
$HOME/.local/bin/uv venv --python 3.14.3 ~/q3-repro-venv

$HOME/.local/bin/uv pip install \
  --python $HOME/q3-repro-venv/bin/python \
  -r requirements.txt

source ~/q3-repro-venv/bin/activate
```

> 패키지가 Windows의 `C:\...` 아래에 있어 WSL에서는 `/mnt/c/...`로 보이는 경우, 가상환경은 패키지 폴더 내부보다 `~/q3-repro-venv`처럼 Linux 홈에 만드는 것을 권장합니다.

## 3. 원본 데이터 배치
주최측 Q3 데이터 ZIP을 **압축 해제**한 뒤 아래 파일을 `data/P3_wave_forecast/` 바로 아래에 넣습니다.

```text
data/P3_wave_forecast/
├─ train_wave.csv
├─ train_atmos.csv
├─ test_context.parquet
├─ test_index.csv
├─ sample_submission.csv        # 제공된 경우
└─ baseline_persistence.csv     # 제공된 경우
```

ZIP 파일 자체를 넣지 말고, `data/P3_wave_forecast/P3_wave_forecast/...`처럼 동일 폴더가 한 번 더 중첩되지 않도록 합니다.

## 4. 최종 제출 파일 재현
가상환경을 활성화한 뒤 **이 ZIP을 압축 해제한 루트 폴더**에서 다음 한 줄을 실행합니다.

```bash
MODE=predict bash run_all.sh q3
```

실행 순서는 자동으로 다음과 같습니다.

```text
공식 원데이터
→ build.py 1.0
→ train_ds (44141, 371) / test_ds (200, 359) 확인
→ 저장된 72개 LightGBM booster 로드
→ analog kNN
→ 원 최종 blend_w.json + persistence + bias correction
→ submissions/submission_q3.csv 생성
→ 기준 제출 MD5 자동 검증
```

정상 실행 시 마지막에 반드시 다음이 표시됩니다.

```text
[PASS] submission_q3.csv md5=74484a49e0b1dcd75b1ec3ead997d289
```

이 `[PASS]`는 생성된 CSV가 동봉된 최종 기준 제출 CSV와 **바이트 단위로 동일**함을 의미합니다.

## 5. 기준 제출 파일만 확인
모델을 실행하지 않고 동봉된 기준 CSV의 무결성만 확인하려면:

```bash
bash run_all.sh verify
```

## 6. 중요한 재현 조건 — HS_MIN=1.0
Q3 최고 성능 제출의 학습 윈도 생성 조건은 `hs0 >= 1.0`입니다. 따라서 최종 재현에서는 반드시:

```bash
python build.py 1.0
```

조건이 적용되어야 합니다. 이 패키지에서는 실수를 방지하기 위해:

1. `q3_wave/build.py`의 기본값도 `1.0`으로 고정했고,
2. `run_all.sh`에서도 `python build.py 1.0`을 명시적으로 호출하며,
3. 생성된 `train_ds`가 `(44141, 371)`인지 자동 검사합니다.

## 7. 모델 구성
최종 예측은 다음 구성요소를 사용합니다.

- `A_delta`: 원시 유의파고 변화량 예측 LightGBM
- `B_smooth`: 평활 타깃 기반 LightGBM
- `D_tuned`: 별도 트리 복잡도/학습률 설정 LightGBM
- `C_log`: 로그 비율 타깃 LightGBM
- `analog`: 과거 유사 궤적 기반 kNN
- `persist`: 현재 유의파고 지속성 예측
- 리드별 NNLS ensemble weight + bias correction

LightGBM은 4개 변형 × 6개 예측 리드 × 3개 seed = **72개 booster**가 `models/q3/q3/`에 포함되어 있습니다.

## 8. 디렉터리 구조

```text
configs/q3/
data/P3_wave_forecast/
docs/
logs/q3/
models/q3/
q3_wave/
submissions/
README.md
requirements.txt
BUILD_INFO.json
run_all.sh
```

## 9. 참고
- `RuntimeWarning: Mean of empty slice`, `All-NaN slice encountered` 등의 경고는 결측 시계열 특징 계산 과정에서 발생할 수 있으며, 검증된 최종 출력에는 영향을 주지 않습니다.
- **최종 제출 재현은 저장된 booster를 사용하는 `MODE=predict`를 사용하십시오.** 동일 seed로 재학습하더라도 LightGBM 학습 결과가 실행 환경에 따라 달라질 수 있으므로, 정확한 leaderboard 제출 파일 재현을 위해서는 동봉 booster를 사용합니다.
- 방법론 상세는 `docs/APPROACH_Q3_ko.md`, 당시 최종 실행 로그는 `logs/q3/logF.txt`를 참고하십시오.
