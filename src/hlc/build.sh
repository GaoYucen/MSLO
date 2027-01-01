#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source build_routingkit.sh

"$cxx" "${flags[@]}" -std=c++17 -c "${MSLO_KERNEL_CPP:-field17/study.cpp}" -o build/mslo.o
for target in paired lowmem; do
    "$cxx" "${flags[@]}" "${rkflags[@]}" "hlc/$target.cpp" build/mslo.o "${rkobjects[@]}" -o "hlc/$target"
done
"$cxx" "${flags[@]}" "${rkflags[@]}" -c hlc/four.cpp -o build/four.o
for ch in byte_fit/merged_ch wp3/wide; do
    "$cxx" "${flags[@]}" -std=c++17 "$ch.cpp" build/four.o build/mslo.o "${rkobjects[@]}" -pthread -o "build/four_${ch##*/}"
done
