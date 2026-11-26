#!/usr/bin/env bash
# Fetch GTOpen at the pinned commit and build gto-server.
#   scripts/build_gtopen.sh [target-dir]      (default: ../GTOpen)
# Afterwards: export GTOPEN_DIR=<target-dir>
# Builds with the CUDA "gpu" feature when an NVIDIA runtime is present, as
# GTOpen's own start.sh does. Needs a Rust toolchain (rustup.rs).
set -euo pipefail
COMMIT=cb52f9a68a0181f35f0d8968aaa1373d88b6e4fd   # GTOpen 1.7.1, keep in sync with solvers/gtopen.py
DIR="${1:-$(cd "$(dirname "$0")/../.." && pwd)/GTOpen}"

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/MatthewPDingle/GTOpen.git "$DIR"
fi
git -C "$DIR" fetch --quiet origin
git -C "$DIR" checkout --quiet "$COMMIT"

FEATURES=""
if command -v nvidia-smi >/dev/null 2>&1 || ldconfig -p 2>/dev/null | grep -q libcuda \
   || [ -e /usr/lib/wsl/lib/libcuda.so.1 ]; then
  FEATURES="--features gpu"
fi
(cd "$DIR" && cargo build --release -p server $FEATURES)
echo "built $DIR/target/release/gto-server ${FEATURES:+(GPU)}"
echo "export GTOPEN_DIR=$DIR"
