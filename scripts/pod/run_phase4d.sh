#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase4d.sh > logs/phase4d.log 2>&1 &
# Answer-mass check: 20 questions, all three readers. Stops the pod 10 min after exit.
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
C="--conds base_observer:transcript observer:transcript followup:transcript"
echo "[$(date)] phase4d full"
python -m observer_interp.phase4 $A $C --n-questions 20 --patch-layers 47 --out-dir results/phase4d
wc -l results/phase4d/*.jsonl
echo "[$(date)] done"
