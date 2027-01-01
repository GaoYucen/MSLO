# MSLO: Fast and Compact Approximate Shortest-Path Distance Queries on Road Networks

Code and result summaries for **MSLO** (*Multi-Source Landmark Oracle*), a compact, search-free approximate distance index for directed road networks.

## Overview

MSLO answers scalar shortest-path distance queries directly from two compressed endpoint records within at most **14 B/vertex** by combining:

1. **128-vertex columnar blocks** with match-aware event-sweep landmark grouping;
2. **Decoupled cross-precision prefix sharing** across bit depths $d \in \{0,\dots,6\}$;
3. **Bounded interval calibration** and **submodularly selected landmark-pair relations** ($m=340$, 6 B each).

Across nine real road networks ordered by $|V|$ (`SYD`, `LU`, `DE`, `FLA`, `VT`, `NH`, `CT`, `MA` with 5.14M vertices, and `FL` with 10.13M vertices):

- **Accuracy & latency (Table 2, full 200k-pair fits)**: `0.229–2.479%` MRE in `0.30–0.79 μs/pair` on 100,000 uniform test pairs per network.
- **Exact-index comparison (4-way same-process timing)**: `10.3–30.2×` higher throughput than Merged CH, `42–88×` smaller index size than HHL, and `3.3–6.6×` smaller size with `1.9–2.9×` higher paired throughput than compact HLC (`46.3–91.9 B/v`). All three exact indexes agree bit-for-bit across all 900,000 test pairs.
- **Learned-baseline comparison ($\le 14$ B/v)**: `1.3–8.7×` lower MRE than the strongest matched-memory learned baseline (`LandmarkNN`, `CatBoost`, `DirectEmb`) on every network, and lower MRE than unconstrained dense ($\ge 264$ B/v) models on 7 of 9 networks.
- **Ablations & error-floor analysis (Tables 4–6, Figure 9)**: Three-seed paired bootstrap means (`0.234–2.502%` MRE), seed-42 relation selection (`0.235–2.506%` MRE), and irreducible $2L$ error-floor shares (`1.28–24.93%`).

## Quick Verification

Run the self-contained summary verifier with Python 3.10+ (standard library only):

```bash
python3 check.py
```

The script validates SHA-256 test-set digest alignment, byte-budget constraints ($\le 14|V|$), exact HLC label counts (`3,150,526,132` entries, 0 fallbacks), and cross-graph accuracy/speedup ratios across:

- `seed_results.csv`: 3-seed paired bootstrap summaries (`42`, `99`, `1234`) on `SYD`, `LU`, `DE`, `FLA`, `VT`, `NH`, and `CT`.
- `hlc_paired_formal02.json`: nine-graph compact HLC size, label verification, and 2-way paired timing summaries (`1.90–3.14×`; the manuscript's unified 4-way same-process benchmark reports `1.9–2.9×`).
- `nine_graphs_learned.csv` & `ma_fl_learned_baselines_20261229.json`: nine-graph learned-baseline comparisons (including `MA` and `FL`) under both dense and $\le 14$ B/v budgets.

## Repository Layout

- `src/byte_fit/`: compact `merged_ch.cpp` contraction-hierarchy baseline.
- `src/envelope/`: landmark grouping and bounded-interval learning (`learn.py`).
- `src/commute20/`: index construction, relation selection, timing harnesses, ablation scripts, and US Census LODES commute classification.
- `src/hlc/`: compact DAG-compressed hub-labeling (`HLC`) implementation (`lowmem.cpp`, `paired.cpp`, `timing.inc`, `build.sh`) using subtree sharing, low-indegree pruning, variable-width packing, and a 2,048-slot open-addressing table.
- `src/wp3/`: large-network pipeline for Massachusetts (`MA`, 5.14M vertices); see `src/wp3/README.md`.
- `src/scale27/`: large-network pipeline for Florida (`FL`, 10.13M vertices); see `src/scale27/README.md`.

## Data Sources & Dependencies

- **Runtime**: C++17 compiler, Python 3.10+, and RoutingKit (for OSM car-routing graph extraction).
- **Public datasets**: OpenStreetMap / Geofabrik extracts (`LU`, `DE`, `VT`, `NH`, `CT`, `MA`, `FL`, ODbL), 9th DIMACS (`FLA`), TNTP (`SYD`), and US Census LEHD LODES 8.5 (2022 intrastate OD tables for `CT`, `DE`, `NH`, `VT`). Raw PBF extracts and multi-GB prebuilt index binaries can be regenerated locally from these public sources using the scripts under `src/`.
