#!/usr/bin/env bash
# Fetch Noam Brown's poker_solver (MIT) at the pinned commit, add our explicit-tree patch
# (so it solves exactly the tree GTOpen built) and build the C++ river solver.
#   scripts/build_poker_solver.sh [target-dir]      (default: ../poker_solver)
# Afterwards: export POKER_SOLVER_BIN=<target-dir>/cpp/build/river_solver_optimized
# Needs cmake and a C++17 compiler. Used only by river_check.py, a research cross-check.
set -euo pipefail
COMMIT=6a10442877ffc8fd28af93e16e279b9bbdd97b2a
HERE="$(cd "$(dirname "$0")" && pwd)"
PATCH="$HERE/patches/poker_solver-explicit-tree.patch"
DIR="${1:-$(cd "$HERE/../.." && pwd)/poker_solver}"

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/noambrown/poker_solver.git "$DIR"
fi
if git -C "$DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patch already applied"
else
  git -C "$DIR" fetch --quiet origin
  git -C "$DIR" checkout --quiet "$COMMIT"
  git -C "$DIR" apply "$PATCH"
fi
cmake -S "$DIR/cpp" -B "$DIR/cpp/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$DIR/cpp/build" --config Release -j
echo "export POKER_SOLVER_BIN=$DIR/cpp/build/river_solver_optimized"
