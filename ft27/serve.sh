#!/usr/bin/env bash
set -euo pipefail
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_DISABLE_PROGRESS_BARS=1
sha256sum -c checksums
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! test -x runtime/bin/vllm; then
  command -v uv >/dev/null || python -m pip install -q uv
  uv venv --python 3.12 runtime
  uv pip install --python runtime/bin/python -r colab-requirements.txt
  uv pip check --python runtime/bin/python
fi
runtime/bin/python - "$1" "$2" "$3" <<'PY'
import sys
from huggingface_hub import snapshot_download
from pathlib import Path
def fetch(repo, rev, link):
    src = Path(snapshot_download(repo, revision=rev, max_workers=4))
    if src.name != rev:
        raise RuntimeError(repo)
    if not link.is_symlink():
        link.symlink_to(src, target_is_directory=True)
    if not link.samefile(src):
        raise RuntimeError(link)
    return src

target = fetch(sys.argv[1], sys.argv[2], Path("model-" + sys.argv[2]))
print("generation_config", (target / "generation_config.json").read_text())
if sys.argv[3].startswith("eagle3:"):
    fetch("llm-jp/llm-jp-4.1-8b-thinking-eagle3", "1091189b0e68bcb63a1274989a2e9d8d5f682b13", Path("draft"))
PY
export HF_HUB_OFFLINE=1
target="model-$2"
mode="$3"
shift 3
if [[ "$mode" == eagle3:* ]]; then
  spec=$(printf '{"method":"eagle3","model":"draft","num_speculative_tokens":%d}' "${mode#*:}")
  set -- --speculative-config "$spec" "$@"
elif [[ "$mode" == ngram_gpu:* ]]; then
  spec=$(printf '{"method":"ngram_gpu","prompt_lookup_min":2,"prompt_lookup_max":5,"num_speculative_tokens":%d}' "${mode#*:}")
  set -- --speculative-config "$spec" "$@"
elif [[ "$mode" != "off" ]]; then
  exit 2
fi
exec runtime/bin/vllm serve "$target" --served-model-name base --host 127.0.0.1 --port 8000 \
  --trust-remote-code --reasoning-parser llmjp4 --reasoning-parser-plugin llm_jp_vllm.llmjp4 \
  --enable-auto-tool-choice --tool-call-parser llmjp4 --tool-parser-plugin llm_jp_vllm.llmjp4 \
  --dtype bfloat16 --kv-cache-dtype auto --enable-prefix-caching --gpu-memory-utilization "${FT27_SPEED_GPU_MEMORY:-0.94}" \
  --max-num-batched-tokens 2048 "$@"
