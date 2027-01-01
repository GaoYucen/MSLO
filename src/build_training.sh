#!/bin/bash
# macOS native dependencies for the Python training and ablation modules.
set -euo pipefail
cd "$(dirname "$0")"
source build_routingkit.sh

lib() {
    local name=$1
    shift
    "$cxx" "${flags[@]}" -std=c++17 -dynamiclib "$@" -o "build/lide-$name.dylib"
}
lib directed-bias directed_bias/directed.cpp
lib scd shared_codes/codec.cpp
lib smallch shared_codes/compact.cpp
lib bf byte_fit/profile.cpp
lib mergedch byte_fit/merged_ch.cpp
lib renew renewal/renew.cpp
lib envelope envelope/split.cpp envelope/reader.cpp
lib joint joint/search.cpp
lib winner joint/routes.cpp
lib detour detour/loss.cpp
lib branches -ffp-contract=off detour/branches.cpp
lib prefix prefix/query.cpp
lib trie13 deploy13/trie.cpp
lib same14 depth14/same.cpp
lib gates15 gates15/local.cpp
lib replay15 gates15/replay.cpp
lib links16 links16/links.cpp
lib field17 field17/study.cpp
lib quota32 -DFIXED_BLOCK_COLUMNS=32 block_learning/fit.cpp
lib hubs12 "${rkflags[@]}" external12/hubs.cpp
lib clock12 -std=c++20 external12/clock.cpp
lib transferscd "${rkflags[@]}" shared_codes/candidates.cpp "${rkobjects[@]}"
lib rk12 "${rkflags[@]}" -DNDEBUG new_roads/phast.cpp "${rkobjects[@]}"
lib chlite "${rkflags[@]}" block_learning/distance_only.cpp "${rkobjects[@]}"
