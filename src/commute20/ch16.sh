set -e
rk=../../paper/evidence/lightweight-exact-20261005/vendor/routingkit
clang++ -O3 -std=c++20 -mcpu=native -pthread -DNDEBUG -DROUTING_KIT_NO_ALIGNED_ALLOC -I "$rk/include" commute20/ch16.cpp "$rk/src/"{contraction_hierarchy,customizable_contraction_hierarchy,nested_dissection,graph_util,timer,vector_io,bit_vector,id_mapper,bit_select}.cpp -o /tmp/ch16
for p in external12/SYD shared_codes/DE field17/LU joint/VT external12/FLA field17/NH new_roads/CT; do
 g=${p##*/}; h=$HOME/research/distance/research_validation/multi_source/$p
 /tmp/ch16 "$h/graph.bin" "/tmp/commute20/$g.ch" >/tmp/commute20/$g.chlog
 cmp "$h/CH.bin" "/tmp/commute20/$g.ch" || echo "diff $g"
done
