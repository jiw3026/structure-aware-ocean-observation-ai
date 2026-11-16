# Q1 재현 패키지 — 수온 센서 이상 탐지

## 한 줄 요약
Spike·noise·flatline·offset·drift의 유형별 특징, 합성 이상 증강, reconstruction residual, 시간축 후처리를 결합한 LightGBM 기반 이상 탐지 모델입니다.

## 실행 환경
- Windows 10/11: **WSL2(Ubuntu) 권장**
- Ubuntu 26.04 x86_64에서도 동일하게 실행 가능
- Python 3.14.x
- GPU 불필요

## 1. Windows에서 최초 1회 환경 준비
PowerShell에서 WSL2/Ubuntu를 설치한 뒤 Ubuntu 터미널에서 다음을 실행합니다.

```bash
sudo apt update
sudo apt install -y python3.14-venv libgomp1
python3 -m venv ~/repro-venv
source ~/repro-venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> WSL에서 패키지가 `/mnt/c/...` 아래에 있을 경우 가상환경은 패키지 폴더 내부가 아니라 `~/repro-venv`처럼 Linux 홈에 만드는 것을 권장합니다.

## 2. 원본 데이터 배치
주최측 원본 데이터 ZIP을 **압축 해제**한 뒤 `train.csv, test.csv, sample_submission.csv, baseline_rule.csv`를
`data/P1_qc_anomaly/` 바로 아래에 넣습니다.
ZIP 자체를 넣지 말고, `data/P1_qc_anomaly/P1_qc_anomaly/...`처럼 동일 폴더가 한 번 더 생기지 않도록 합니다.

## 3. 실행
가상환경을 활성화한 뒤 이 패키지의 루트 폴더에서:

```bash
MODE=predict bash run_all.sh q1
```

정상 실행 시 `submissions/submission_q1.csv`가 생성되고 마지막에 다음과 같이 표시됩니다.

```text
[PASS] submission_q1.csv md5=1e1df5a2080fa3f0a38b2b819a640b8f
```

이 `[PASS]`는 동봉된 기준 제출 CSV와 바이트 단위로 동일함을 의미합니다.

## 4. 기준 제출만 확인
```bash
bash run_all.sh verify
```

## 5. 구성
```text
configs/q1/
data/P1_qc_anomaly/
docs/
logs/q1/
models/q1/
q1_anomaly/
submissions/
README.md
requirements.txt
BUILD_INFO.json
run_all.sh
```

## 6. 재현 확인
이 문항은 Windows + WSL2 환경에서 주최측 원데이터부터 `MODE=predict`로 실제 실행하여 위 MD5와 **정확히 일치하는 `[PASS]`를 확인**했습니다.
