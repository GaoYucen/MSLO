# Florida (`FL`, 10.13M vertices) Scaling Pipeline

Build and evaluation scripts for the Florida OpenStreetMap network (`FL`), extending the `src/wp3/` pipeline to 10.13M vertices.

## Input Graph & Setup

- **Source**: Geofabrik Florida extract (`florida-261214.osm.pbf`, OpenStreetMap contributors, ODbL), downloadable via `python3 download.py FL florida`.
- **32-bit grouping helper (`FL/partition32.py`)**: Uses a `uint32` temporary group vector and frees scratch buffers before recursion to reduce peak build RAM on 10M-vertex graphs, preserving identical vertex permutations and deployed MSLO formats.

## Build & Evaluation Workflow

1. Build the native binaries in `src/wp3/` (`bash ../wp3/compile.sh`).
2. Download the input extract and run the pipeline:
   ```bash
   python3 download.py FL florida
   bash run.sh
   ```
3. Build timings start from the weighted graph and OD endpoints; `Single` and `Precision` reuse shared preprocessing stages and record incremental build costs. Peak RSS reports process high-water marks across build stages, and `FL/check_split.py` verifies split disjointness, test digests, and Dijkstra spot-checks.
