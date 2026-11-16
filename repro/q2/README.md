# Q2 재현 패키지 — 연직 수온 구조 복원

## 한 줄 요약
Layer 5 관측 여부에 따라 Case A/B를 분리하고, PCHIP 기반 연직 프로파일·동일계절 가중·shape-ratio를 결합해 중간층 수온을 복원하는 모델입니다.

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
주최측 원본 데이터 ZIP을 **압축 해제**한 뒤 `observations.csv, test_index.csv, sample_submission.csv, baseline_interp.csv`를
`data/P2_profile_restore/` 바로 아래에 넣습니다.
ZIP 자체를 넣지 말고, `data/P2_profile_restore/P2_profile_restore/...`처럼 동일 폴더가 한 번 더 생기지 않도록 합니다.

## 3. 실행
가상환경을 활성화한 뒤 이 패키지의 루트 폴더에서:

```bash
MODE=predict bash run_all.sh q2
```

정상 실행 시 `submissions/submission_q2.csv`가 생성되고 마지막에 다음과 같이 표시됩니다.

```text
[PASS] submission_q2.csv md5=6e03749165cbb0b4afed30ddb9b9ba82
```

이 `[PASS]`는 동봉된 기준 제출 CSV와 바이트 단위로 동일함을 의미합니다.

## 4. 기준 제출만 확인
```bash
bash run_all.sh verify
```

## 5. 구성
```text
configs/q2/
data/P2_profile_restore/
docs/
logs/q2/
models/q2/
q2_profile/
submissions/
README.md
requirements.txt
BUILD_INFO.json
run_all.sh
```

## 6. 재현 확인
이 문항은 Windows + WSL2 환경에서 주최측 원데이터부터 `MODE=predict`로 실제 실행하여 위 MD5와 **정확히 일치하는 `[PASS]`를 확인**했습니다.
