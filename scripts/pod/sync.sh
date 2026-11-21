#!/usr/bin/env bash
# Run LOCALLY.  scripts/pod/sync.sh push|pull <ssh-host> <ssh-port>
set -euo pipefail
DIR=${1:?push|pull}; HOST=${2:?host}; PORT=${3:?port}
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
cd "$(dirname "$0")/../.."
if [ "$DIR" = push ]; then
  rsync -rlptz --no-owner --no-group -e "$SSH" --exclude __pycache__ --exclude .pytest_cache --exclude .venv --exclude .git --exclude 'introspective-oversight/.git' \
    --exclude results --exclude 'data/hp*' --exclude logs ./ "root@$HOST:/workspace/observer-interp/"
else
  rsync -az -e "$SSH" "root@$HOST:/workspace/observer-interp/results/" results/
  rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.jsonl' --exclude '*' \
    "root@$HOST:/workspace/observer-interp/data/" data/
  rsync -az -e "$SSH" "root@$HOST:/workspace/observer-interp/logs/" logs/ || true
fi
