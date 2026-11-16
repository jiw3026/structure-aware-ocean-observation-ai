#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2
W=$(pwd); MODE=${MODE:-predict}
link_data(){ local code_dir="$1" data_dir="$2"; [ -d "$W/data/$data_dir" ] || { echo "[ERROR] missing data/$data_dir"; exit 2; }; ln -sfn "$W/data/$data_dir" "$W/$code_dir/$data_dir"; }
expected_md5(){ python - "$1" <<'PY_MD5'
import json,sys
print(json.load(open('BUILD_INFO.json',encoding='utf-8'))['submission_md5'][sys.argv[1]])
PY_MD5
}
actual_md5(){ python - "$1" <<'PY_MD5'
import hashlib,sys
h=hashlib.md5()
with open(sys.argv[1],'rb') as f:
    for c in iter(lambda:f.read(1<<20),b''): h.update(c)
print(h.hexdigest())
PY_MD5
}
verify_file(){ local fn="$1" exp got; exp=$(expected_md5 "$fn"); got=$(actual_md5 "$W/submissions/$fn"); if [ "$exp" = "$got" ]; then echo "[PASS] $fn md5=$got"; else echo "[FAIL] $fn expected=$exp got=$got"; return 1; fi; }
run_q1(){ cd "$W/q1_anomaly"; link_data q1_anomaly P1_qc_anomaly; python build1.py; if [ "$MODE" = train ]; then python aug.py 6; python train2m.py faug.parquet oof_proba2.npy; LOAD_MODELS=0 OUT=submission_p1.csv python final1m.py faug.parquet ../configs/q1/post_cfg4.json; else LOAD_MODELS=1 OUT=submission_p1.csv python final1m.py unused.parquet ../configs/q1/post_cfg4.json; fi; cp submission_p1.csv "$W/submissions/submission_q1.csv"; cd "$W"; verify_file submission_q1.csv; }
case "${1:-q1}" in q1) run_q1;; verify) verify_file submission_q1.csv;; *) echo "usage: MODE=predict bash run_all.sh [q1|verify]"; exit 2;; esac
