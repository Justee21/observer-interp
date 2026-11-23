#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase4.sh > logs/phase4.log 2>&1 &
# Dry run (6 questions) then the full run; stops this pod 10 min after exit.
set -euo pipefail
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ
stop_pod() {
  echo "[$(date)] EXIT: job ended; pod stops in ${STOP_DELAY:-600}s"
  sleep "${STOP_DELAY:-600}"
  echo "[$(date)] stopping pod $RUNPOD_POD_ID"
  curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
    -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
}
trap stop_pod EXIT
export HF_HOME=/workspace/hf
cd /workspace/observer-interp
source /workspace/venv/bin/activate
A="--adapter Transluce/Observer-Qwen3.6-27B"
echo "[$(date)] phase4 dry"
python -m observer_interp.phase4 $A --n-questions 6 --patch-layers 31,63 --out-dir results/phase4_dry
wc -l results/phase4_dry/*.jsonl
echo "[$(date)] phase4 full"
python -m observer_interp.phase4 $A --out-dir results/phase4
wc -l results/phase4/*.jsonl
echo "[$(date)] done"
