#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase2.sh dry  > logs/phase2_dry.log 2>&1 &
#                  nohup scripts/pod/run_phase2.sh full > logs/phase2_full.log 2>&1 &
# "full" stops this pod 10 min after exit (success or failure), leaving time to rsync results.
set -euo pipefail
MODE=${1:?usage: run_phase2.sh dry|full|transcript-dry|transcript}
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ
stop_pod() {
  echo "[$(date)] EXIT: job ended; pod stops in ${STOP_DELAY:-600}s"
  sleep "${STOP_DELAY:-600}"
  echo "[$(date)] stopping pod $RUNPOD_POD_ID"
  curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
    -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
}
case "$MODE" in full|transcript) trap stop_pod EXIT;; esac
export HF_HOME=/workspace/hf
cd /workspace/observer-interp
source /workspace/venv/bin/activate
START=$(date +%s)
ADAPTER=Transluce/Observer-Qwen3.6-27B
if [ "$MODE" = dry ]; then
  ARGS="--limit 6 --alphas 2 --layer-sets late:55,56,59,60 --out-dir results/phase2_dry"
elif [ "$MODE" = full ]; then
  ARGS="--out-dir results/phase2"
else
  T="--conditions observer_transcript,observer_transcript_random,followup_transcript"
  [ "$MODE" = transcript-dry ] && T="$T --limit 6 --alphas 2 --layer-sets late:55,56,59,60"
  ARGS="$T --out-dir results/phase2_${MODE//-/_}"
fi
echo "[$(date)] phase2 $MODE"
python -m observer_interp.phase2 --adapter $ADAPTER $ARGS
OUT=${ARGS##*--out-dir }
wc -l $OUT/rows.jsonl $OUT/regen.jsonl
echo "[$(date)] done in $(( ($(date +%s) - START) / 60 )) min"
