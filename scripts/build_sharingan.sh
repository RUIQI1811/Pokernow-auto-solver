#!/usr/bin/env bash
# Fetch Poker Sharingan (Apache-2.0, a third-party Pluribus re-implementation) at the
# pinned commit and build the tools the sparring opponent needs.
#   scripts/build_sharingan.sh [target-dir]      (default: ../poker-sharingan)
# Afterwards: export SHARINGAN_DIR=<target-dir>
# Then get a blueprint and the card buckets, see docs/sparring-sharingan.md.
# Upstream runs on Linux / macOS only. On Windows (Git Bash) sharingan-windows.patch adds the
# file mapping and positioned IO it lacks; the strategy code is untouched.
set -euo pipefail
COMMIT=6a11d9b4e44e4819ed5eacb53552118ed1374f1b   # keep in sync with solvers/sharingan.py
DIR="${1:-$(cd "$(dirname "$0")/../.." && pwd)/poker-sharingan}"

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/markokraemer/poker-sharingan.git "$DIR"
fi
git -C "$DIR" fetch --quiet origin
git -C "$DIR" checkout --quiet "$COMMIT"
EXE=""
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    EXE=".exe"
    PATCH="$(cd "$(dirname "$0")" && pwd)/sharingan-windows.patch"
    [ -f "$DIR/sharingan-1/blueprint/src/sys.rs" ] || git -C "$DIR" apply --ignore-whitespace "$PATCH"
    ;;
esac
# panic=unwind: a panicking search answers from the blueprint instead of ending the server
(cd "$DIR" && RUSTFLAGS="-C target-cpu=native" cargo build --release --locked \
  -p sharingan-serve -p pluribus -p abstraction --config 'profile.release.panic="unwind"')
echo "built $DIR/target/release/sharingan-serve$EXE"
echo "export SHARINGAN_DIR=$DIR"
