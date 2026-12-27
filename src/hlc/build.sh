#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${ROUTINGKIT_DIR:?Set ROUTINGKIT_DIR to a RoutingKit checkout}"
: "${MSLO_KERNEL_CPP:?Set MSLO_KERNEL_CPP to the MSLO native query kernel source}"

clang++ -std=c++17 -mcpu=native -O3 -c "$MSLO_KERNEL_CPP" -o mslo.o
for target in paired lowmem; do
  clang++ -std=c++20 -O3 -mcpu=native -pthread -DROUTING_KIT_NO_ALIGNED_ALLOC \
    -I "$ROUTINGKIT_DIR/include" "${target}.cpp" mslo.o \
    "$ROUTINGKIT_DIR/src/"{contraction_hierarchy,customizable_contraction_hierarchy,nested_dissection,graph_util,timer,vector_io,bit_vector,id_mapper,bit_select}.cpp \
    -o "$target"
done
