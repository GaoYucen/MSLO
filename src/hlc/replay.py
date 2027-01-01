"""Replay one archived Table 2 workload, checking inputs before timing."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

SRC = Path(__file__).resolve().parents[1]
METHODS = ("hlc", "mslo", "hhl", "ch")


def verify(path, size, digest=None):
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes")
    if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path}: SHA-256 differs from the archived workload")


def main():
    archive = json.loads((SRC.parent / "paired_4way_9graphs.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", choices=archive)
    for field in ("ch", "hubs", "pairs", "index", "truth"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    r = archive[args.network]
    count = r["verified_pairs"]
    verify(args.hubs, r["hhl_bytes"])
    verify(args.pairs, 8 * count, r["od_sha256"])
    verify(args.index, r["mslo_bytes"], r["mslo_index_sha256"])
    verify(args.truth, 4 * count, r["hhl_output_sha256"])
    verify(Path(str(args.truth) + ".mslo"), 8 * count, r["mslo_output_sha256"])
    kernel = "four_wide" if args.network in ("MA", "FL") else "four_merged_ch"
    command = [SRC / "build" / kernel, args.network, args.ch, args.hubs,
               args.pairs, args.index, args.truth]
    output = subprocess.check_output(command, text=True)
    rows = [line.split() for line in output.splitlines() if line.strip()]
    if ["VERIFIED_PAIRS", str(count)] not in rows:
        raise ValueError("missing exact verification")
    if (["CHBYTES", str(r["ch_bytes"])] not in rows or
            not any(row[0] == "BUILD" and row[-1] == str(r["hlc_bytes"]) for row in rows)):
        raise ValueError("serialized sizes differ from the archive")
    rounds = [{} for _ in range(6)]
    for row in rows:
        if row[0] == "ROUND":
            _, epoch, method, us = row
            batch = rounds[int(epoch)]
            name = METHODS[int(method)]
            if name in batch:
                raise ValueError("duplicate method in one round")
            batch[name] = float(us)
    if any(set(batch) != set(METHODS) for batch in rounds):
        raise ValueError("expected a warmup and five complete paired rounds")
    result = dict(network=args.network, verified_pairs=count,
                  order=[list(batch) for batch in rounds])
    for name in METHODS:
        times = [batch[name] for batch in rounds[1:]]
        result[name + "_rounds"] = times
        result[name + "_us"] = statistics.median(times)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
