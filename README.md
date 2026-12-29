# Fast and Compact Approximate Shortest-Path Distance Queries on Road Networks

Run `python3 check.py` from the repository root with Python 3.10+ and assertions enabled. No downloads or third-party packages are needed. The script verifies:

1. **Development-network accuracy (`seed_results.csv`)**: 105 aggregate rows across seven road networks (`CT`, `DE`, `VT`, `FLA`, `SYD`, `LU`, `NH`) and three paired bootstrap seeds (`42`, `99`, `1234`), checking seed coverage, test-set SHA-256 digest agreement, and the `<= 14 B/v` budget for compact indexes (`Single`, `Precision`, `MSLO`).
2. **Nine-graph paired HLC benchmark (`hlc_paired_formal02.json`)**: bit-exact verification counts (`3,150,526,132` label entries across `CT`, `DE`, `VT`, `FLA`, `SYD`, `LU`, `NH`, `MA`, and `FL` with 0 fallbacks), test-set digest agreement with `seed_results.csv` on the seven development graphs, serialized sizes (`46.35--91.94 B/v`, `3.3--6.6x` larger than 14 B/v MSLO), and same-process paired query throughput (`1.9--3.1x` faster than our compact HLC implementation).
3. **Nine-graph learned-baseline comparison (`nine_graphs_learned.csv`, `ma_fl_learned_baselines_20261229.json`)**: full aligned Table 1 (3-seed paired bootstrap), Table 3 (20-stage full-data schedule), and Table 4 (`<= 14 B/v` matched-memory comparison against `LandmarkNN`, `CatBoost`, and `Directed embedding`) across all nine networks including `MA` and `FL`, verifying SHA-256 test-digest alignment, serialized byte caps (`<= 14|V|`), win counts (`7/9` in Tables 1 and 3; `9/9` in Table 4), and matched-memory error reductions (`1.31--8.70x` relative to the strongest compressed baseline on each graph; up to `13.07x` across all three baselines).

This verification script checks archived summaries and digests without rerunning training or remeasuring live latency.

## Source layout

- `src/byte_fit`, `src/envelope`, `src/commute20`: packed layout construction, relation selection, exact controls, cost measurement, and US Census LODES commute classification.
- `src/wp3`, `src/scale27`: large-network scaling studies for Massachusetts (`MA`, 5.14M vertices) and Florida (`FL`, 10.13M vertices) from Geofabrik OSM extracts.
- `src/hlc`: our compact hub-label compression (`HLC`) implementation (`paired.cpp`, `lowmem.cpp`, `timing.inc`, `build.sh`) built directly over the same HHL labels using DAG subtree sharing, low-indegree pruning, variable-width packing, and a 2048-slot open-addressing hash table (without the original paper's token reordering or greedy flattening).

The dataset-specific build scripts document the original directory layout and assume prebuilt native libraries, RoutingKit, public graph extracts (OpenStreetMap/Geofabrik, DIMACS `FLA`, TNTP `SYD`, US Census LODES 2022), training labels, and local helper modules; raw inputs and multi-GB binary indexes are excluded from GitHub.
