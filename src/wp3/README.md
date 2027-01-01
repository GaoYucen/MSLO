# Massachusetts (`MA`, 5.14M vertices) Scaling Pipeline

Build and evaluation scripts for the Massachusetts OpenStreetMap network (`MA`).

## Input Graph

- **Source**: Geofabrik Massachusetts extract (`massachusetts-261214.osm.pbf`, OpenStreetMap contributors, ODbL), `https://download.geofabrik.de/north-america/us/massachusetts/`
- **Checksums**:
  - MD5: `83b2eedb7e9906a1ab824def02d825a5`
  - SHA-256: `2e2dc13c5e457eac886287d3f7979c364f7b83e725d1d0e0f0a15cabd415723a`
- **Graph extraction (`roads.cpp`)**: Uses RoutingKit car directions and speeds, excludes ferry edges (`route=ferry`, `highway=ferry`, `ferry=yes`), rounds travel times to positive milliseconds, retains the minimum-weight parallel arc, and extracts the largest strongly connected component.

## Build & Evaluation Workflow

1. Compile native C++ binaries (`roads.cpp`, `wide.cpp`, HHL/CH helpers) via `bash compile.sh`.
   - `wide.cpp` widens the Merged CH neighbor entry to 32 bits (24-bit vertex ID + 2 direction flags) to accommodate graphs exceeding $2^{22}$ vertices while keeping 3-byte rank IDs.
2. Run the end-to-end construction and evaluation pipeline via `bash run.sh`.
3. Optional verification scripts (`check_split.py`, `preflight.py`) check ordered-pair SHA-256 digests, split disjointness, cross-index exact agreement (CH, Merged CH, HHL), and directed Dijkstra spot-checks.

## Measurement Scope

- Offline build timings start from the weighted SCC graph and OD endpoints, covering CH construction, training labels, candidate SSSPs, candidate code generation, grouping, 14 validation layouts, and the final seed-42 fit.
- Peak RSS records process high-water marks; deployed serialized sizes report on-disk index bytes excluding build-time scratch structures.
