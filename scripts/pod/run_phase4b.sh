#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase4b.sh > logs/phase4b.log 2>&1 &
# Phase 4 follow-ups: patch only the user or assistant span; base follow-up reader. Stops the pod 10 min after exit.
set -euo pipefail
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ
stop_pod() {
  echo "[$(date)] EXIT: job ended; pod stops in ${STOP_DELAY:-600}s"
  sleep "${STOP_DELAY:-600}"
  curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
    -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
}
trap stop_pod EXIT
export HF_HOME=/workspace/hf
cd /workspace/observer-interp
source /workspace/venv/bin/activate
A="--adapter Transluce/Observer-Qwen3.6-27B"
C="--conds observer:assistant observer:user followup:transcript"
echo "[$(date)] phase4b dry"
python -m observer_interp.phase4 $A $C --n-questions 4 --patch-layers 47 --out-dir results/phase4b_dry
echo "[$(date)] phase4b full"
python -m observer_interp.phase4 $A $C --patch-layers 31,47 --out-dir results/phase4b
wc -l results/phase4b/*.jsonl
echo "[$(date)] done"
