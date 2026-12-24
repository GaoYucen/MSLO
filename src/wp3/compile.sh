set -eu
rk=../../paper/evidence/lightweight-exact-20261005/vendor/routingkit
sed "s/std::memory_order::memory_order_seq_cst/std::memory_order_seq_cst/g" "$rk/src/osm_decoder.cpp" > /tmp/lide-ct-decoder.cpp
clang++ -I "$rk/src" -std=c++20 -mcpu=native -O3 -pthread -DROUTING_KIT_NO_ALIGNED_ALLOC -I "$rk/include" wp3/roads.cpp /tmp/lide-ct-decoder.cpp "$rk/src/"{osm_profile,protobuf,buffered_asynchronous_reader,file_data_source,timer,bit_vector,bit_select}.cpp -lz -o /tmp/wp3-ct-import

clang++ -O3 -std=c++17 -mcpu=native -dynamiclib wp3/wide.cpp -o /tmp/wp3wide.dylib
