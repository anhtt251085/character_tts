#!/usr/bin/env bash
# Build the optional TinyASR runner (GPL-3.0, internal tests only). Needs git and cargo.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=$(sed -n 's/^TINY_COMMIT = "\(.*\)"/\1/p' asr/engines.py)
repo=.work/tinyasr/repo
if [ ! -d "$repo" ]; then
  git init -q "$repo"
  git -C "$repo" remote add origin https://github.com/dkaraush/tinyasr
fi
git -C "$repo" fetch -q --depth 1 origin "$commit"
git -C "$repo" checkout -q FETCH_HEAD
for f in vi ja en-es-it-pt; do gunzip -kf "$repo/models/$f.tzf.gz"; done
gunzip -kf "$repo/models/silero_vad.onnx.gz"
cargo build --release --manifest-path asr/tinyasr_runner/Cargo.toml --target-dir .work/tinyasr/target
