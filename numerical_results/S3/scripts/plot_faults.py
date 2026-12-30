from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


STATUS = {
    "Demonstrated successfully": 2,
    "Demonstrated unsuccessfully": 0,
    "Not supported": -1,
    "Not applicable": np.nan,
    "Not tested": np.nan,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.summary)
    rows = []
    for _, row in data.iterrows():
        scenario = row.scenario
        if scenario == "reference":
            continue
        supported_recovery = scenario in {"adios_read_1_failures", "adios_read_2_failures"}
        if scenario == "adios_read_6_failures":
            recovery = "Not supported"
        elif supported_recovery:
            recovery = "Demonstrated successfully" if row.recovery_success_rate else "Demonstrated unsuccessfully"
        else:
            recovery = "Not applicable"
        rows.append({
            "scenario": scenario,
            "Detection": "Demonstrated successfully" if row.detection_rate else "Demonstrated unsuccessfully",
            "Localization": "Demonstrated successfully" if row.localization_accuracy else "Demonstrated unsuccessfully",
            "Automatic recovery": recovery,
            "Coherent termination": "Demonstrated successfully" if row.coherent_termination else "Demonstrated unsuccessfully",
            "Checkpoint restart": "Not applicable",
        })
    matrix = pd.DataFrame(rows).set_index("scenario")
    numeric = matrix.map(STATUS.get)
    cmap = sns.color_palette(["#b33c3c", "#e5e7eb", "#1f7a5a"], as_cmap=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.6 * len(matrix))))
    sns.heatmap(numeric, vmin=-1, vmax=2, cmap=cmap, annot=matrix, fmt="", cbar=False, linewidths=1, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    args.out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out / "S3_1_fault_capabilities.png", dpi=300)
    fig.savefig(args.out / "S3_1_fault_capabilities.pdf")
    plt.close(fig)

    latency = data[data.recovery_latency_seconds.notna()][["scenario", "recovery_latency_seconds"]]
    if not latency.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(latency, x="scenario", y="recovery_latency_seconds", color="#147d64", ax=ax)
        ax.tick_params(axis="x", rotation=30)
        ax.set(ylabel="measured recovery latency (s)", xlabel="")
        fig.tight_layout()
        fig.savefig(args.out / "S3_3_recovery_overhead.png", dpi=300)
        fig.savefig(args.out / "S3_3_recovery_overhead.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
