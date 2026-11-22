#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase1.sh dry  > logs/phase1_dry.log 2>&1 &
#                  nohup scripts/pod/run_phase1.sh full > logs/phase1_full.log 2>&1 &
# "full" stops this pod 10 min after exit (success or failure), leaving time to rsync results.
set -euo pipefail
MODE=${1:?usage: run_phase1.sh dry|full}
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ
stop_pod() {
  echo "[$(date)] EXIT: job ended; pod stops in ${STOP_DELAY:-600}s"
  sleep "${STOP_DELAY:-600}"
  echo "[$(date)] stopping pod $RUNPOD_POD_ID"
  curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
    -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
}
[ "$MODE" = full ] && trap stop_pod EXIT
export HF_HOME=/workspace/hf
cd /workspace/observer-interp
source /workspace/venv/bin/activate
START=$(date +%s)
if [ "$MODE" = dry ]; then
  ARGS="--limit 30 --causal-n 10 --fluency-n 3 --alphas 1,4 --out-dir results/phase1_dry"
else
  ARGS="--out-dir results/phase1"
fi
echo "[$(date)] phase1 $MODE"
python -m observer_interp.phase1 --stage all --stable data/hp/stable_questions.jsonl $ARGS
for f in probe gate1; do echo "== $f"; python -c "import json,sys; d=json.load(open(sys.argv[1])); d.pop('test_questions',None); print(json.dumps(d)[:1500])" ${ARGS##*--out-dir }/$f.json; done
echo "[$(date)] done in $(( ($(date +%s) - START) / 60 )) min"
