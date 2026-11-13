#!/usr/bin/env bash
# Numeric regression check for the tardits arch (RAT recurrent + hyper attention).
# Builds the two small harnesses against the local llama.cpp build and compares
# against the goldens in tardits2gguf/goldens (PyTorch `step`/forward references).
#
# usage: tardits2gguf/tools/check_parity.sh [models_dir] [vocab] [tolerance]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODELS="${1:-$ROOT/models/tardits}"
VOCAB="${2:-$HOME/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt}"
TOL="${3:-1e-4}"
PROMPT="The quick brown fox jumps over the lazy dog."
cd "$ROOT"

CXX=${CXX:-g++}
CXXFLAGS="-O2 -std=c++17 -Iinclude -Iggml/include"
LIBS="-Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,$ROOT/build/bin"
$CXX $CXXFLAGS tardits2gguf/tools/tardits_parity.cpp -o build/tardits_parity $LIBS
$CXX $CXXFLAGS tardits2gguf/tools/tardits_prefill.cpp -o build/tardits_prefill $LIBS

fail=0
check() { # name, cmd, expected-arg
    local name="$1"; shift
    if out=$("$@" 2>/dev/null | grep -E "max_abs_diff" ); then
        local d
        d=$(echo "$out" | sed -E 's/.*max_abs_diff=([0-9.eE+-]+).*/\1/')
        if awk -v d="$d" -v t="$TOL" 'BEGIN{exit !(d+0 <= t+0)}'; then
            echo "PASS $name ($out)"
        else
            echo "FAIL $name ($out) > $TOL"; fail=1
        fi
    else
        echo "FAIL $name (no output)"; fail=1
    fi
}

check "rat   single-step" ./build/tardits_parity  "$MODELS/rat45m.gguf"  52 tardits2gguf/goldens/rat45m_t0.f32
check "hyper single-step" ./build/tardits_parity  "$MODELS/hyper11m.gguf" 52 tardits2gguf/goldens/hyper11m_t0.f32
check "rat   prefill-44"  ./build/tardits_prefill "$MODELS/rat45m.gguf"   "$VOCAB" "$PROMPT" tardits2gguf/goldens/rat45m_last.f32 44
check "hyper prefill-44"  ./build/tardits_prefill "$MODELS/hyper11m.gguf" "$VOCAB" "$PROMPT" tardits2gguf/goldens/hyper11m_last.f32 44

# hypercomplex levels 2-4: deterministic random-init fixtures (make_random_fixtures.py)
for f in quat oct sed ratquat ratoct ratsed hyper128 rat128; do
    if [[ -f "$MODELS/${f}_random.gguf" ]]; then
        check "${f} single-step" ./build/tardits_parity  "$MODELS/${f}_random.gguf" 52 "tardits2gguf/goldens/${f}_random_t0.f32"
        check "${f} prefill-44"  ./build/tardits_prefill "$MODELS/${f}_random.gguf" "$VOCAB" "$PROMPT" "tardits2gguf/goldens/${f}_random_last.f32" 44
    else
        echo "SKIP ${f} (no fixture: run tools/make_random_fixtures.py + convert)"
    fi
done
exit $fail
