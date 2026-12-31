#!/usr/bin/env bash
# One venv per candidate: their torch/transformers pins conflict.
#   bash bench/setup_envs.sh cu128 vcp2 vnt3 moss qwen score     (GPU host)
#   bash bench/setup_envs.sh cpu   score                         (no GPU)
#   bash bench/setup_envs.sh cu128 live                          (speech input and live loop)
# Run `python -m bench.registry fetch ...` first: packages install from the
# pinned upstream commits in .work/code. Needs uv, git and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."
build=$1; shift
code=$PWD/.work/code
pip() {
  local env=$1; shift
  uv pip install -q -p ".work/envs/$env" --index-url "https://download.pytorch.org/whl/$build" \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match soundfile pyyaml "$@"
}
for env in "$@"; do
  uv venv -q -p 3.12 ".work/envs/$env"
  case $env in
    vcp2)  pip vcp2 torch==2.8.0 torchaudio==2.8.0 "voxcpm @ file://$code/VoxCPM" ;;
    vnt3)  pip vnt3 torch==2.8.0 torchaudio==2.8.0 transformers==4.57.6 "numba>=0.61" "vieneu @ file://$code/VieNeu-TTS" ;;
    moss)  pip moss torch==2.9.1 torchaudio==2.9.1 torchcodec==0.8.1 transformers==5.0.0 accelerate \
             safetensors==0.6.2 numpy==2.1.0 einops==0.8.1 scipy==1.16.2 librosa==0.11.0 tiktoken==0.12.0 orjson==3.11.4 ;;
    qwen)  pip qwen torch==2.8.0 torchaudio==2.8.0 "qwen-tts @ file://$code/Qwen3-TTS" ;;
    mn100) pip mn100 torch==2.7.0 torchaudio==2.7.0 transformers==4.57.1 sentencepiece numpy ;;
    score) pip score torch==2.8.0 torchaudio==2.8.0 faster-whisper "transformers>=5.27.0" speechbrain requests librosa huggingface_hub pytest ;;
    live)  pip live torch==2.8.0 torchaudio==2.8.0 faster-whisper "transformers>=5.27.0" librosa huggingface_hub \
             "silero-vad==6.3" onnxruntime aiohttp "anthropic>=2.25,<3" "fugashi[unidic-lite]" pytest ;;
    *) echo "unknown env: $env" >&2; exit 1 ;;
  esac
  uv pip freeze -q -p ".work/envs/$env" > ".work/envs/$env.lock"
  echo "ready: .work/envs/$env"
done
