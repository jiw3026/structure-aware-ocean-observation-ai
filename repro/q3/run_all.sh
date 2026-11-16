#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2
W=$(pwd)
MODE=${MODE:-predict}

link_data(){
  local code_dir="$1" data_dir="$2"
  [ -d "$W/data/$data_dir" ] || { echo "[ERROR] missing data/$data_dir"; exit 2; }
  for f in train_wave.csv train_atmos.csv test_context.parquet test_index.csv; do
    [ -f "$W/data/$data_dir/$f" ] || { echo "[ERROR] missing data/$data_dir/$f"; exit 2; }
  done
  ln -sfn "$W/data/$data_dir" "$W/$code_dir/$data_dir"
}

expected_md5(){
  python - "$1" <<'PY_MD5'
import json,sys
print(json.load(open('BUILD_INFO.json',encoding='utf-8'))['submission_md5'][sys.argv[1]])
PY_MD5
}

actual_md5(){
  python - "$1" <<'PY_MD5'
import hashlib,sys
h=hashlib.md5()
with open(sys.argv[1],'rb') as f:
    for c in iter(lambda:f.read(1<<20),b''):
        h.update(c)
print(h.hexdigest())
PY_MD5
}

verify_file(){
  local fn="$1" exp got
  exp=$(expected_md5 "$fn")
  got=$(actual_md5 "$W/submissions/$fn")
  if [ "$exp" = "$got" ]; then
    echo "[PASS] $fn md5=$got"
  else
    echo "[FAIL] $fn expected=$exp got=$got"
    return 1
  fi
}

run_q3(){
  if [ "$MODE" != "predict" ]; then
    echo "[ERROR] Q3 exact leaderboard replay uses the included 72 saved boosters."
    echo "        Run: MODE=predict bash run_all.sh q3"
    echo "        Retraining can produce different trees and may overwrite the exact-replay model state."
    exit 2
  fi

  cd "$W/q3_wave"
  link_data q3_wave P3_wave_forecast

  # CRITICAL: the final leaderboard submission used HS_MIN=1.0.
  # This yields train_ds shape (44141, 371) with the official Q3 data.
  python build.py 1.0

  python - <<'PY_CHECK'
import pandas as pd
tr=pd.read_parquet('train_ds.parquet')
te=pd.read_parquet('test_ds.parquet')
print(f"[Q3] train_ds={tr.shape} test_ds={te.shape}")
if tr.shape != (44141, 371):
    raise SystemExit(f"[ERROR] unexpected train_ds shape {tr.shape}; expected (44141, 371). Check official data and HS_MIN=1.0.")
if te.shape != (200, 359):
    raise SystemExit(f"[ERROR] unexpected test_ds shape {te.shape}; expected (200, 359). Check official data.")
PY_CHECK

  LOAD_MODELS=1 python final.py
  cp submission_q3.csv "$W/submissions/submission_q3.csv"
  cd "$W"
  verify_file submission_q3.csv
}

case "${1:-q3}" in
  q3) run_q3;;
  verify) verify_file submission_q3.csv;;
  *) echo "usage: MODE=predict bash run_all.sh [q3|verify]"; exit 2;;
esac
