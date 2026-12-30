from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def read_jsonl(paths) -> list[dict]:
    return [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("numerical_results/S1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage_rows, adios_rows = [], []
    for manifest_path in args.root.glob("**/job_manifest.json"):
        manifest = json.loads(manifest_path.read_text())
        if str(manifest.get("profile_data", "0")) != "1":
            continue
        for record in read_jsonl((manifest_path.parent / "telemetry").glob("rank-*.jsonl")):
            if record.get("event") == "optimizer_step" and record.get("phase") == "measurement":
                stage_rows.append({
                    "nodes": manifest["nodes"], "rank": record.get("rank"),
                    "data": record.get("data_seconds"), "forward": record.get("forward_seconds"),
                    "backward_and_communication": record.get("backward_opt_seconds"),
                    "atoms": record["atoms"], "edges": record["edges"],
                })
        for record in read_jsonl((manifest_path.parent / "telemetry").glob("adios-rank-*.jsonl")):
            adios_rows.append({
                "nodes": manifest["nodes"], "rank": record["rank"],
                "elapsed_seconds": record["elapsed_seconds"], "bytes_read": record["bytes_read"],
                "retries": record["retries"], "sample_index": record["sample_index"],
            })
    if not stage_rows or not adios_rows:
        raise RuntimeError("no completed detailed profiling runs")
    stages = pd.DataFrame(stage_rows)
    adios = pd.DataFrame(adios_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = stages.groupby("nodes").agg(
        data_median=("data", "median"), data_p95=("data", lambda x: np.percentile(x, 95)),
        forward_median=("forward", "median"), forward_p95=("forward", lambda x: np.percentile(x, 95)),
        backward_median=("backward_and_communication", "median"),
        backward_p95=("backward_and_communication", lambda x: np.percentile(x, 95)),
        atoms_min=("atoms", "min"), atoms_median=("atoms", "median"), atoms_max=("atoms", "max"),
        edges_min=("edges", "min"), edges_median=("edges", "median"), edges_max=("edges", "max"),
    ).reset_index()
    io = adios.groupby("nodes").agg(
        reads=("sample_index", "size"), bytes_read=("bytes_read", "sum"),
        read_latency_median=("elapsed_seconds", "median"),
        read_latency_p95=("elapsed_seconds", lambda x: np.percentile(x, 95)),
        retries=("retries", "sum"),
    ).reset_index()
    summary.to_csv(args.out / "stage_timings.csv", index=False)
    io.to_csv(args.out / "adios_read_summary.csv", index=False)

    plot = stages.melt(id_vars="nodes", value_vars=["data", "forward", "backward_and_communication"],
                       var_name="stage", value_name="seconds")
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(plot, x="nodes", y="seconds", hue="stage", showfliers=False, ax=ax)
    ax.set(xlabel="compute nodes", ylabel="per-rank stage time (s)")
    fig.tight_layout()
    fig.savefig(args.out / "stage_breakdown.png", dpi=300)
    fig.savefig(args.out / "stage_breakdown.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(adios, x="nodes", y="elapsed_seconds", showfliers=False, color="#147d64", ax=ax)
    ax.set(xlabel="compute nodes", ylabel="ADIOS sample-read latency (s)")
    fig.tight_layout()
    fig.savefig(args.out / "adios_read_latency.png", dpi=300)
    fig.savefig(args.out / "adios_read_latency.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
