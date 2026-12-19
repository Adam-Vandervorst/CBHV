#!/usr/bin/env bash
# Use this CBHV checkout and a separate Rattle toolchain.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
CBHV=$(cd "$root/.." && pwd)
RATTLE=${RATTLE:-"$HOME/rattle"}
if [[ ! -f "$RATTLE/rattle/logic/assembly/antt-project.json" ]]; then
    echo "Set RATTLE to the Rattle checkout containing antt/ and rattle/ (see $root/README.md)." >&2
    exit 1
fi
RATTLE=$(cd "$RATTLE" && pwd)
export PATH="$RATTLE/antt/target/release:$PATH"
mode=${1:-check}
family=${2:-threshold}
usage() {
    echo "usage: $0 [check|recheck|emit|negative|reference|test|bench] [threshold|majority]" >&2
    exit 2
}
case "$family" in
    threshold) project=Threshold; file=threshold.S ;;
    majority) project=Majority; file=grid.S ;;
    *) usage ;;
esac
src="$root/$family"
case "$mode" in
    check|recheck|emit|reference) ;;
    negative) [[ $family == threshold ]] || usage ;;
    test|bench)
        if [[ $mode == test && $family != threshold ]]; then usage; fi
        if [[ $(uname -sm) != 'Linux x86_64' ]] || ! grep -qw avx512f /proc/cpuinfo ||
          { [[ $family == threshold ]] && { ! grep -qw avx512bw /proc/cpuinfo || ! grep -qw avx512dq /proc/cpuinfo; }; }; then
            echo 'Execution needs Linux x86-64 with AVX-512F and, for threshold, BW and DQ' >&2
            exit 1
        fi
        ;;
    *) usage ;;
esac
require_tool() {
    if ! command -v "$1" >/dev/null; then
        echo "Missing $1. Build the AnTT tools first (see $root/README.md)." >&2
        exit 1
    fi
}
if [[ $mode != reference ]]; then require_tool antt; fi
if [[ $mode == recheck ]]; then require_tool antt-core; fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export ANTT_CACHE_DIR="$work/cache"
if [[ $mode == reference ]]; then
    printf 'core %s/rattle/library/core/src/lib.rt\n%s %s/reference/main.rt\n' \
        "$RATTLE" "$family" "$src" > "$work/crates"
    cd "$RATTLE/rattle"
    WORK="$work/stage" reference/stage0/stage0.sh --unproved "$work/crates" "$work/reference"
    "$work/reference"
    echo "Rattle SIMD $family reference tests passed"
    exit
fi
cp -R "$src/src" "$work/"
cd "$work"
python3 - "$RATTLE" "$project" <<'PY'
import json, sys
from pathlib import Path
assembly = Path(sys.argv[1]) / "rattle/logic/assembly"
project = json.loads((assembly / "antt-project.json").read_text())
mounts = {k: str((assembly / v).resolve()) for k, v in project["mounts"].items()}
mounts[project["name"]] = str(assembly)
project.update(name=sys.argv[2], mounts=mounts)
Path("antt-project.json").write_text(json.dumps(project))
PY
if [[ $mode == recheck ]]; then
    antt check src
    antt-core --kernel both --allow-native-ext nat,char,string "$ANTT_CACHE_DIR"
else
    antt check --no-cache src >&2
fi
if [[ $mode == negative ]]; then
    # Mutate only a temporary copy of the instruction list.
    sed 's/use before, vpbroadcast_general/use before, not_after, vpbroadcast_general/;s/vpcmpu before size8/vpcmpu not_after size8/' \
        "$src/src/Assembly.antt" > src/Assembly.antt
    if antt check --no-cache src/Small.antt > rejection 2>&1; then
        echo 'The incorrect non-strict comparison was accepted' >&2
        exit 1
    fi
    grep -m1 -E 'Finish.antt:.*TypeMismatch:.*compare' rejection || { head -c 1500 rejection >&2; exit 1; }
    echo 'AnTT rejected count >= t in the 8-bit kernel.'
    exit
fi
antt nf --no-cache --whole src/Assembly.antt kernels | python3 "$src/emit.py" > "$file"
if [[ $mode == emit ]]; then
    cat "$file"
    exit
fi
echo "Assembled $family kernels."
if [[ $mode == test ]]; then
    g++ -std=c++20 -O2 "$src/raw.cpp" "$file" -o raw
    ./raw
    exit
fi
if [[ $mode == bench ]]; then
    flags=(-std=c++20 -O3 -march=native -ffast-math -DNOPARALLELISM -DDIMENSION=8192
           -ffunction-sections -fdata-sections -I"$CBHV")
    g++ "${flags[@]}" -c "$src/check.cpp" -o driver.o
    gcc -c "$file" -o generated.o
    modes=(gcc)
    if [[ $family == majority ]]; then modes+=(peeled); fi
    if command -v icpx >/dev/null; then modes+=(icpx); fi
    for variant in "${modes[@]}"; do
        compiler=g++
        extra=()
        case $variant in
            peeled) extra=(--param=max-completely-peeled-insns=20000 --param=max-completely-peel-times=32) ;;
            icpx) compiler=icpx ;;
        esac
        echo "$variant  $("$compiler" --version | head -1)"
        "$compiler" "${flags[@]}" "${extra[@]}" -c "$src/original.cpp" -o original.o
        "$compiler" -no-pie -Wl,--gc-sections driver.o generated.o original.o -o compare
        ./compare
        nm -S -C compare | grep -E ' T (counts|csa)(8|16|32)$| T grid19$|logic_majority_into_avx512<.*19>'
    done
fi
