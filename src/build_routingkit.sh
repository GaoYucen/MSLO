# Source from a build script after changing directory to src/.
: "${ROUTINGKIT_DIR:?Set ROUTINGKIT_DIR to the absolute path of a RoutingKit source tree}"
cxx=${CXX:-clang++}
flags=(-O3 -mcpu=native)
rkflags=(-std=c++20 -pthread -DROUTING_KIT_NO_ALIGNED_ALLOC -I "$ROUTINGKIT_DIR/include")
mkdir -p build
rkobjects=()
for unit in contraction_hierarchy customizable_contraction_hierarchy nested_dissection graph_util timer vector_io bit_vector id_mapper bit_select; do
    obj=build/rk-$unit.o
    "$cxx" "${flags[@]}" "${rkflags[@]}" -fPIC -c "$ROUTINGKIT_DIR/src/$unit.cpp" -o "$obj"
    rkobjects+=("$obj")
done
