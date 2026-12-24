#!/usr/bin/env bash
set -euo pipefail

COMPILER="auto"
THREADS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --compiler)
      COMPILER="${2:-auto}"
      shift 2
      ;;
    --threads)
      THREADS="${2:-0}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--compiler auto|clang|gcc] [--threads N]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TARGET_DIR="$REPO_ROOT/target"
DEPS_DIR="$TARGET_DIR/simdjson-bench-deps"
SIMD_INC_DIR="$DEPS_DIR/simdjson"
DATA_DIR="$DEPS_DIR/jsonexamples"
TANUKI_TARGET_DIR="$TARGET_DIR/simdjson-bench-target"
SIMD_EXE="$DEPS_DIR/simdjson_ref"
OUT_FILE="$TARGET_DIR/bench_vs_simdjson_unix.txt"

SIMD_CPP_REF="$REPO_ROOT/scripts/simdjson-bench/simdjson_ref.cpp"
SIMD_LIB_CPP="$SIMD_INC_DIR/simdjson.cpp"
SIMD_LIB_H="$SIMD_INC_DIR/simdjson.h"
COMMIT_FILE="$SIMD_INC_DIR/commit.txt"
TANUKI_MANIFEST="$REPO_ROOT/scripts/simdjson-bench/tanuki_ref/Cargo.toml"

REQUIRED_CORPORA=(
  apache_builds.json canada.json citm_catalog.json github_events.json
  gsoc-2018.json instruments.json marine_ik.json mesh.json
  mesh.pretty.json numbers.json random.json twitter.json
  twitterescaped.json update-center.json amazon_cellphones.ndjson
)

NEEDS_DEPS=0
if [[ ! -f "$SIMD_LIB_CPP" || ! -f "$SIMD_LIB_H" ]]; then
  NEEDS_DEPS=1
else
  for c in "${REQUIRED_CORPORA[@]}"; do
    if [[ ! -f "$DATA_DIR/$c" ]]; then
      NEEDS_DEPS=1
      break
    fi
  done
fi

if [[ "$NEEDS_DEPS" -eq 1 ]]; then
  echo "Fetching upstream simdjson & simdjson-data into target/simdjson-bench-deps ..."
  mkdir -p "$SIMD_INC_DIR" "$DATA_DIR"
  TMP_FETCH="$(mktemp -d "$DEPS_DIR/_fetch.XXXXXX")"
  cleanup() { rm -rf "$TMP_FETCH"; }
  trap cleanup EXIT
  if [[ ! -f "$SIMD_LIB_CPP" || ! -f "$SIMD_LIB_H" ]]; then
    git clone --depth 1 https://github.com/simdjson/simdjson.git "$TMP_FETCH/simdjson" >/dev/null
    cp "$TMP_FETCH/simdjson/singleheader/simdjson.h" "$SIMD_LIB_H"
    cp "$TMP_FETCH/simdjson/singleheader/simdjson.cpp" "$SIMD_LIB_CPP"
    git -C "$TMP_FETCH/simdjson" rev-parse --short HEAD > "$COMMIT_FILE" || true
  fi
  git clone --depth 1 https://github.com/simdjson/simdjson-data.git "$TMP_FETCH/simdjson-data" >/dev/null
  for c in "${REQUIRED_CORPORA[@]}"; do
    if [[ ! -f "$DATA_DIR/$c" ]]; then
      cp "$TMP_FETCH/simdjson-data/jsonexamples/$c" "$DATA_DIR/$c"
    fi
  done
fi

SIMD_COMMIT="unknown"
if [[ -f "$COMMIT_FILE" ]]; then
  SIMD_COMMIT="$(tr -d '[:space:]' < "$COMMIT_FILE")"
fi

CXX=""
if [[ "$COMPILER" == "auto" ]]; then
  if command -v clang++ >/dev/null 2>&1; then
    CXX="clang++"
  elif command -v g++ >/dev/null 2>&1; then
    CXX="g++"
  fi
elif [[ "$COMPILER" == "clang" ]]; then
  CXX="$(command -v clang++ || true)"
elif [[ "$COMPILER" == "gcc" ]]; then
  CXX="$(command -v g++ || true)"
fi

if [[ -z "$CXX" ]]; then
  echo "No suitable C++ compiler (clang++/g++) found on PATH." >&2
  exit 1
fi

MARCH_FLAG="-march=native"
if ! echo 'int main(){return 0;}' | "$CXX" -x c++ - -march=native -fsyntax-only >/dev/null 2>&1; then
  MARCH_FLAG=""
fi

CXX_FLAGS=(-O3 -DNDEBUG -std=c++20 ${MARCH_FLAG:+$MARCH_FLAG} -pthread -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP "-I$SIMD_INC_DIR")
echo "Building simdjson_ref with $CXX (unity build) ..."
"$CXX" "${CXX_FLAGS[@]}" "$SIMD_CPP_REF" -o "$SIMD_EXE"

export RUSTFLAGS="-C target-cpu=native"
echo "Building tanuki_ref with RUSTFLAGS='$RUSTFLAGS' ..."
cargo build --release --manifest-path "$TANUKI_MANIFEST" --target-dir "$TANUKI_TARGET_DIR"
TANUKI_EXE="$TANUKI_TARGET_DIR/release/tanuki_ref"

CPU_MODEL="unknown"
if [[ -r /proc/cpuinfo ]]; then
  CPU_MODEL="$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | sed 's/^[[:space:]]*//')"
elif command -v sysctl >/dev/null 2>&1; then
  CPU_MODEL="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
fi
NCPU="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
CXX_VER="$("$CXX" --version | head -n 1)"

{
  echo "=== SYSTEM INFO ==="
  echo "Timestamp (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "OS: $(uname -srm)"
  echo "CPU: $CPU_MODEL ($NCPU logical)"
  echo "rustc: $(rustc --version)"
  echo "cargo: $(cargo --version)"
  echo "git HEAD: $(git rev-parse --short HEAD)"
  echo "RUSTFLAGS: $RUSTFLAGS"
  echo "simdjson commit: $SIMD_COMMIT"
  echo "simdjson C++ compiler: $CXX ($CXX_VER)"
  echo "simdjson C++ flags: -O3 -DNDEBUG -std=c++20 ${MARCH_FLAG:+$MARCH_FLAG }-pthread -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP"
  echo ""
} | tee "$OUT_FILE"

BENCH_ARGS=("$DATA_DIR" "$DATA_DIR")
if [[ "$THREADS" -gt 0 ]]; then
  BENCH_ARGS+=("--threads" "$THREADS")
fi

run_logged() {
  local title="$1"
  local exe="$2"
  # Wake KVM guest/host vCPUs out of idle P-states before Suite 1 begins.
  awk 'BEGIN{s=0; for(i=0;i<15000000;i++) s+=i}' >/dev/null 2>&1 || true
  echo "=== $title ===" | tee -a "$OUT_FILE"
  "$exe" "${BENCH_ARGS[@]}" 2>&1 | tee -a "$OUT_FILE"
  echo "" | tee -a "$OUT_FILE"
}

run_logged "simdjson_ref" "$SIMD_EXE"
run_logged "tanuki_ref" "$TANUKI_EXE"

echo "Done! Results saved to: $OUT_FILE"
