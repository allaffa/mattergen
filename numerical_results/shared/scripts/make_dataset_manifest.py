from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    dataset_link = REPO / "datasets/OMat24-v2.bp"
    dataset = dataset_link.resolve(strict=True)
    checkpoint = REPO / "experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt"
    bpls = os.environ.get(
        "BPLS", "/lus/flare/projects/HydraGNN/mlupopa/MatterGen-Installation-Aurora/adios2/bin/bpls"
    )
    listing = subprocess.check_output([bpls, str(dataset_link)], text=True)
    splits = {}
    for split in ("trainset", "valset", "testset"):
        values = {}
        for variable in ("natoms", "atomic_numbers"):
            match = re.search(rf"^\s+\S+\s+{split}/{variable}\s+\{{([^}}]+)\}}", listing, re.MULTILINE)
            if not match:
                raise RuntimeError(f"bpls did not report {split}/{variable}")
            shape = "{" + match.group(1) + "}"
            values[variable] = shape
        splits[split] = {
            "structures": int(re.findall(r"\d+", values["natoms"])[0]),
            "natoms_shape": values["natoms"],
            "atomic_numbers_shape": values["atomic_numbers"],
        }
    files = sorted((path for path in dataset.iterdir() if path.is_file()), key=lambda path: path.name)
    h = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    manifest = {
        "dataset_name": "OMat24-v2",
        "repository_path": str(dataset_link),
        "resolved_path": str(dataset),
        "format": "ADIOS2 BP",
        "adios2_version": subprocess.check_output([bpls, "--version"], text=True).strip(),
        "total_bytes": sum(path.stat().st_size for path in files),
        "file_count": len(files),
        "files": [{"name": path.name, "bytes": path.stat().st_size} for path in files],
        "splits": splits,
        "sampler": {
            "type": "torch.utils.data.distributed.DistributedSampler",
            "shuffle": True,
            "seed_default": 0,
            "epoch": 0,
            "reproducibility": "All ranks receive the same seed/epoch; the union of rank-local batches is the global fixed workload for S2.",
        },
        "checkpoint": {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": h.hexdigest(),
        },
    }
    out = REPO / "numerical_results/shared/dataset_manifests/OMat24-v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
