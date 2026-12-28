#!/usr/bin/env bash
# Build the three-player CFR library (tools/multiway_cfr) for this machine's CPU.
# Needs a Rust toolchain (rustup.rs); no other dependency.
set -euo pipefail
cd "$(dirname "$0")/../tools/multiway_cfr"
RUSTFLAGS="-C target-cpu=native" cargo build --release
echo "built $(ls "$PWD"/target/release/*multiway_cfr.{so,dll,dylib} 2>/dev/null)"
