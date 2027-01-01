# MSLO: Fast and Compact Approximate Shortest-Path Distance Queries on Road Networks

Official code and reproducibility artifacts for **MSLO** (*Multi-Source Landmark Oracle*), a compact, block-compressed learned distance index for directed road networks.

MSLO answers scalar shortest-path distance queries directly from two compressed endpoint records within at most **14 B/vertex** by combining:

1. **Match-aware columnar landmark learning** over 128-vertex spatial blocks via a single-pass event sweep;
2. **Decoupled cross-precision prefix sharing** across bit depths $d \in \{0,\dots,6\}$ optimized via trie dynamic programming;
3. **Bounded interval calibration** paired with **submodularly selected landmark-pair relations** ($m = 340$, 6 B each) for search-free upper-bound clipping.

## Main Results Across Nine Road Networks

MSLO accuracy uses full 200k-pair fits from [the learned-baseline results](nine_graphs_learned.csv). MSLO latency and index sizes use the seed-42 bootstrap index in [the four-way benchmark](paired_4way_9graphs.json). All four methods ran in one process on the same 100,000 ordered test pairs per graph, with zero mismatches among exact indexes.

| Graph | Vertices | MSLO MRE (%) | MSLO Time (μs) | vs. Merged CH (Speed) | vs. HHL (Size) | vs. HLC (Size / Speed) | vs. Best ≤ 14 B/v Learned (MRE) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SYD** | 29,405 | 2.479 | 0.30 | 22.5× | 44.1× | 6.6× / 1.9× | 1.78× |
| **LU** | 626,809 | 2.204 | 0.37 | 26.1× | 53.3× | 3.9× / 2.8× | 1.31× |
| **DE** | 659,493 | 0.902 | 0.38 | 20.8× | 49.6× | 3.5× / 2.6× | 3.15× |
| **FLA** | 1,070,376 | 0.229 | 0.71 | 25.1× | 42.1× | 3.3× / 2.2× | 8.52× |
| **VT** | 1,497,909 | 0.420 | 0.62 | 10.3× | 45.2× | 3.6× / 1.9× | 8.70× |
| **NH** | 2,217,924 | 0.776 | 0.65 | 16.5× | 57.3× | 3.6× / 2.3× | 4.39× |
| **CT** | 2,901,216 | 0.589 | 0.65 | 23.0× | 70.5× | 3.7× / 2.7× | 5.01× |
| **MA** | 5,139,112 | 0.570 | 0.73 | 27.5× | 79.9× | 4.0× / 2.7× | 4.37× |
| **FL** | 10,127,090 | 0.454 | 0.79 | 30.2× | 88.0× | 4.0× / 2.9× | 4.78× |

- **Dense learned comparison ($\ge 264$ B/v)**: MSLO outperforms unconstrained dense `LandmarkNN` and `CatBoost` on **7 of 9 networks** under both the 4-stage 3-seed protocol and the extended 20-stage (patience 4) check (`1.64–4.88×` lower MRE on those 7 networks).
- **Exact HLC verification**: `3,150,526,132` verified label entries with 0 fallbacks across all 9 networks.
- **Ablations**: Three-seed paired bootstrap means (`0.234–2.502%` MRE), seed-42 relation selection (`0.235–2.506%` MRE), and irreducible $2L$ error-floor shares (`1.28–24.93%`).

## Quick Verification

Verify all archived digests, byte budgets ($\le 14|V|$), 4-way paired exact-index ratios, HLC label counts, and learned-baseline comparisons using Python 3.10+ (standard library only):

```bash
python3 check.py
```

## Replaying the four-way benchmark

The summary checker reads archived results. To rerun the query kernels, build on Apple silicon with macOS, Clang with C++20 support, and a [RoutingKit](https://github.com/RoutingKit/RoutingKit) source checkout containing both `include/` and `src/`. Run these commands from the repository root.

```bash
export ROUTINGKIT_DIR=/absolute/path/to/RoutingKit
bash src/hlc/build.sh
python3 src/hlc/replay.py SYD /path/to/CH.bin /path/to/hubs.bin \
  /path/to/SYD.pairs /path/to/SYD14.bin /path/to/SYD.d
```

The example assumes a prepared SYD workload. The repository distributes source, checksums and summary data. Large graph files, indexes, training snapshots and query binaries must be supplied separately. For a given network, use the following mutually consistent inputs.

| Input | Contents |
| --- | --- |
| `CH.bin` | RoutingKit contraction hierarchy for the same vertex ordering |
| `hubs.bin` | HHL labels from `src/external12/hubs.cpp` |
| `SYD.pairs` | 100,000 ordered pairs, two little-endian uint32 vertex IDs per row |
| `SYD14.bin` | Seed-42 bootstrap MSLO index, named `MSLO42.bin` on MA and FL |
| `SYD.d` | 100,000 exact uint32 distances in query order |
| `SYD.d.mslo` | 100,000 reference float64 predictions beside the truth file, using its name plus `.mslo` |

The runner checks the pair, index and reference SHA-256 digests against [the archive](paired_4way_9graphs.json). It selects the wide CH encoding for MA and FL. The C++ process verifies HHL, HLC and Merged CH against the exact distances and MSLO against its reference predictions, then runs one warmup and five shuffled rounds. JSON on stdout contains the order, measured rounds and medians in microseconds per pair. Compare timings only within the same invocation. The older `paired` and `lowmem` executables are three-method reference tools.

## Building training dependencies

For the macOS training code, install [the Python dependencies](requirements.txt) in a Python 3.11+ environment and set `ROUTINGKIT_DIR` as above. Run the two build scripts sequentially because they share object files.

```bash
bash src/build_training.sh
cd src
python3 -c 'import sys; sys.path.insert(0, "commute20"); import build_cost'
```

The native libraries for grouping, calibration, prefix allocation, relation selection and evaluation live in `src/build/`. The import check needs no graph data. The historical training drivers assume the working directory is `src/`, with prepared graph files under `~/research/distance/research_validation/multi_source/` or `~/research/distance/wp3/`. Some drivers also use intermediate files in temporary directories. See the per-network scripts for preprocessing steps and file names.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `check.py` | Self-contained artifact verifier for all 9 networks and SHA-256 test-set digests |
| `paired_4way_9graphs.json` | 4-way same-process paired timing and verification results (Table 2) |
| `nine_graphs_learned.csv` | 9-graph learned-baseline results (4-stage dense, 20-stage dense, $\le 14$ B/v) |
| `seed_results.csv` | 3-seed paired bootstrap summaries (`42`, `99`, `1234`) across 7 core networks |
| `hlc_paired_formal02.json` | Compact HLC sizes, label counts, and 2-way paired timing summaries |
| `ma_fl_learned_baselines_20261229.json` | Extended protocol metadata and learned-baseline records for `MA` and `FL` |
| `src/shared_codes/` | Core MSLO codec (`codec.cpp`), candidate generation (`candidates.cpp`), compact graph/CH storage (`compact.cpp`), and encoding utilities |
| `src/byte_fit/` | Compact `merged_ch.cpp` contraction-hierarchy baseline |
| `src/external12/` | Exact HHL/CH wrapper (`exact12.py`), hub builder (`hubs.cpp`), and timing harness (`clock.cpp`) |
| `src/envelope/` | Bounded-interval learning (`learn.py`) |
| `src/unified19/` | Unified training, baseline, and single-landmark control runners |
| `src/commute20/` | Index serialization, relation selection, timing harnesses, ablations, and LODES evaluation |
| `src/joint/` | Landmark layout search and iterative calibration |
| `src/field17/` | Packed MSLO query kernel and relation selection |
| `src/hlc/` | Four-way benchmark (`four.cpp`, `replay.py`) and earlier three-method tools |
| `src/wp3/` | Large-network pipeline for Massachusetts (`MA`, 5.14M vertices); see [`src/wp3/README.md`](src/wp3/README.md) |
| `src/scale27/` | Large-network pipeline for Florida (`FL`, 10.13M vertices); see [`src/scale27/README.md`](src/scale27/README.md) |

## Environment & Datasets

- **C++ / RoutingKit**: Requires a C++17 compiler and RoutingKit for OSM car-graph extraction. Set `ROUTINGKIT_DIR=/path/to/RoutingKit` before running `src/wp3/compile.sh` or `src/commute20/ch16.sh`.
- **Python**: `check.py` uses only the Python standard library; training and learned-baseline scripts use the packages listed in [`requirements.txt`](requirements.txt).
- **Public datasets**: OpenStreetMap / Geofabrik extracts (`LU`, `DE`, `VT`, `NH`, `CT`, `MA`, `FL`, ODbL), 9th DIMACS (`FLA`), TNTP (`SYD`), and US Census LEHD LODES 8.5 (2022 intrastate OD tables for `CT`, `DE`, `NH`, `VT`).

## Citation

```bibtex
@unpublished{gao2027mslo,
  author = {Yucen Gao and Jingru Yang and Xinyu Zhuang and Xikai Wei and Bin Wang and Xiaochun Yang},
  title  = {Fast and Compact Approximate Shortest-Path Distance Queries on Road Networks},
  note   = {Manuscript under review},
  year   = {2027},
  url    = {https://github.com/GaoYucen/MSLO}
}
```

## License

Released under the [MIT License](LICENSE).
