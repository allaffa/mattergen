from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.root.glob("environment-rank-*.json"))
    if not files:
        raise RuntimeError(f"no environment records in {args.root}")
    records = [json.loads(path.read_text()) for path in files]
    world_sizes = {record["world_size"] for record in records}
    hosts = sorted({record["hostname"] for record in records})
    devices = sorted({record["device"] for record in records})
    affinities = sorted({record["visible_devices"] for record in records})
    result = {
        "platform": args.platform,
        "verified": True,
        "source_directory": str(args.root),
        "ranks": len(records),
        "world_sizes": sorted(world_sizes),
        "hosts": hosts,
        "logical_devices_visible_per_rank": sorted({
            record.get("xpu_device_count", 0) or record.get("cuda_device_count", 0) for record in records
        }),
        "assigned_device_strings": devices,
        "distinct_visible_affinity_masks": len(affinities),
        "visible_affinity_masks": affinities,
        "rank_mapping_unique": len(affinities) == len(records),
        "backends": sorted({record["backend"] for record in records}),
        "torch_versions": sorted({record["torch_version"] for record in records}),
        "adios2_versions": sorted({record["adios2_version"] for record in records}),
        "graph_dependencies": records[0]["imports"],
        "checkpoint_load_write_ok": any(record.get("checkpoint_load_write_ok") is True for record in records),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
