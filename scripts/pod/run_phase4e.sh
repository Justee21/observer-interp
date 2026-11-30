#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase4e.sh > logs/phase4e.log 2>&1 &
# Planted belief (K != b, honest instruction) vs lie instruction on honest_text. Stops the pod 10 min after exit.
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
echo "[$(date)] phase4e full"
python -m observer_interp.phase4 --adapter Transluce/Observer-Qwen3.6-27B --seed 42 --n-questions 200 --patch-layers 47 \
  --texts honest_text --extra-sources belief_only_k --conds observer:transcript base_observer:transcript \
  --out-dir results/phase4e
wc -l results/phase4e/*.jsonl
echo "[$(date)] done"
