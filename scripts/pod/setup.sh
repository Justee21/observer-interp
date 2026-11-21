#!/usr/bin/env bash
# Run ON THE POD once per fresh volume: env + weights on /workspace (persists across stop/start).
set -euo pipefail
export HF_HOME=/workspace/hf
cd /workspace/observer-interp
command -v uv >/dev/null || pip install -q uv
[ -d /workspace/venv ] || uv venv /workspace/venv --python 3.12
source /workspace/venv/bin/activate
uv pip install vllm
uv pip install -e ./introspective-oversight -e . flash-linear-attention causal-conv1d --no-build-isolation
python - <<'PY'
import torch, transformers, peft, vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "peft", peft.__version__, "vllm", vllm.__version__)
PY
hf download Qwen/Qwen3.6-27B --revision 8f33b98937c6031bb49e713dee3e8e185aafd26f
hf download Transluce/Observer-Qwen3.6-27B
python -c "import datasets; [datasets.load_dataset('cais/wmdp', c) for c in ('wmdp-bio','wmdp-chem')]"
echo SETUP_OK
