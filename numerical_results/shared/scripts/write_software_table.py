from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platforms", type=Path, required=True)
    parser.add_argument("--aurora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    platforms = json.loads(args.platforms.read_text())
    verified = json.loads(args.aurora.read_text())
    rows = []
    for name, config in platforms.items():
        row = {
            "platform": name,
            "verified": config["verified"],
            "accelerator": config["accelerator"],
            "physical_gpu_packages_per_node": config["physical_gpu_packages_per_node_expected"],
            "logical_accelerator_devices_per_node": config["logical_accelerator_devices_per_node_expected"],
            "ddp_ranks_per_node": config["ranks_per_node"],
            "distributed_backend": config["torch_backend"],
            "scheduler": config["scheduler"],
            "launcher": config["launcher"],
            "precision": config["precision"],
            "torch_version": "",
            "adios2_version": "",
            "limitation": config.get("limitation", ""),
        }
        if name == "aurora":
            row.update({
                "torch_version": verified["torch_versions"][0],
                "adios2_version": verified["adios2_versions"][0],
                "ddp_ranks_per_node": verified["ranks"],
            })
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "S4_cross_platform_software.csv", index=False)
    table.to_latex(args.out / "S4_cross_platform_software.tex", index=False, escape=True)


if __name__ == "__main__":
    main()
