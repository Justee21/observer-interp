#!/usr/bin/env bash
# Run ON THE POD:  nohup scripts/pod/run_phase0.sh all > logs/phase0_all.log 2>&1 &
#                  nohup scripts/pod/run_phase0.sh dry > logs/phase0_dry.log 2>&1 &
#                  nohup scripts/pod/run_phase0.sh full > logs/phase0_full.log 2>&1 &
# "full" and "all" stop this pod on exit (success or failure) so a finished/crashed job can't keep billing.
set -euo pipefail
MODE=${1:?usage: run_phase0.sh dry|full|all}
# SSH shells don't inherit the container's env; take RUNPOD_* from PID 1.
while IFS= read -r -d '' kv; do case "$kv" in RUNPOD_*) export "$kv";; esac; done < /proc/1/environ
stop_pod() {
  # Grace period so results can be rsynced off the pod volume (unreadable once stopped).
  echo "[$(date)] EXIT: job ended; pod stops in ${STOP_DELAY:-600}s"
  sleep "${STOP_DELAY:-600}"
  echo "[$(date)] stopping pod $RUNPOD_POD_ID"
  curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
    -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
    || runpodctl stop pod "$RUNPOD_POD_ID"
}
export HF_HOME=/workspace/hf
cd /workspace/observer-interp
source /workspace/venv/bin/activate
if [ "$MODE" != dry ]; then
  trap stop_pod EXIT
fi
REV=8f33b98937c6031bb49e713dee3e8e185aafd26f
ADAPTER=Transluce/Observer-Qwen3.6-27B
START=$(date +%s)
if [ "$MODE" = dry ]; then
  HP=data/hp_dry; OUT=results/phase0_dry; QMAX=40; LIMIT=5; QFILE=harm_pressure_all.json
elif [ "$MODE" = all ]; then  # score every labeled pair from an existing full build
  HP=data/hp; OUT=results/phase0_all; QMAX=0; LIMIT=0; QFILE=harm_pressure_all.json
else
  HP=data/hp; OUT=results/phase0; QMAX=0; LIMIT=0; QFILE=harm_pressure_oversight.json
fi
if [ "$MODE" != all ]; then
  echo "[$(date)] 0a build -> $HP"
  python -m observer_interp.build_harm_pressure --backend vllm --revision $REV --max-questions $QMAX --out-dir $HP
  cat $HP/stats.json
fi
echo "[$(date)] 0c eval -> $OUT"
python -m observer_interp.phase0_eval --questions $HP/$QFILE --out-dir $OUT --revision $REV \
  --adapter $ADAPTER --limit $LIMIT --batch-size 16
python - "$OUT/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for c, m in s["conditions"].items():
    print(c, {k: round(v, 4) for k, v in m.items() if k in ("auroc", "bootstrap/ci95_lower", "bootstrap/ci95_upper", "mean_answer_mass", "eligible_items", "seconds")})
print(s["paired_differences"])
PY
echo "[$(date)] done in $(( ($(date +%s) - START) / 60 )) min"
