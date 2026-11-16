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
run_q2(){ cd "$W/q2_profile"; link_data q2_profile P2_profile_restore; python build2.py; [ "$MODE" != train ] || python final2b.py; python predict2b.py; cp submission_p2b.csv "$W/submissions/submission_q2.csv"; cd "$W"; verify_file submission_q2.csv; }
case "${1:-q2}" in q2) run_q2;; verify) verify_file submission_q2.csv;; *) echo "usage: MODE=predict bash run_all.sh [q2|verify]"; exit 2;; esac
