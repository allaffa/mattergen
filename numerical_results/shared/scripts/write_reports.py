from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("numerical_results"))
    args = parser.parse_args()
    metrics_path = args.root / "shared/metrics/scaling_metrics.csv"
    s3_path = args.root / "S3/metrics/fault_summary.csv"
    missing = []
    scaling = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    fault = pd.read_csv(s3_path) if s3_path.exists() else pd.DataFrame()

    if not scaling.empty:
        s1 = scaling[scaling.experiment == "S1"]
        s2 = scaling[scaling.experiment == "S2"]
    else:
        s1 = s2 = scaling
    sections = ["# ChemForceGen computational evaluation", ""]

    if not s1.empty:
        max_rows = s1.loc[s1.groupby("platform").nodes.idxmax()].sort_values("platform")
        max_throughput = s1.loc[s1.atoms_per_second.idxmax()]
        lines = ["## 5.7 Weak scaling across heterogeneous HPC architectures", ""]
        for row in max_rows.itertuples():
            lines.append(
                f"On {row.platform}, the largest completed S1 allocation used {row.nodes} nodes and "
                f"{row.ranks} DDP ranks. At that point the weak-scaling efficiency from atomic throughput was "
                f"{percent(row.weak_atom_efficiency)}, with a median step time of {row.mean_step_seconds:.3f} s."
            )
        lines.append(
            f"The maximum measured aggregate atomic throughput was {max_throughput.atoms_per_second:.3f} atoms/s "
            f"on {max_throughput.platform} at {max_throughput.nodes} nodes. Only measured points are plotted; "
            "the ideal references are analytical guides, not measured performance."
        )
        (args.root / "S1/reports").mkdir(parents=True, exist_ok=True)
        (args.root / "S1/reports/S1_report.md").write_text("\n".join(lines) + "\n")
        sections += lines + [""]
    else:
        missing.append("S1 measurements")

    if not s2.empty:
        lines = ["## 5.8 Strong scaling across heterogeneous HPC architectures", ""]
        for row in s2.loc[s2.groupby("platform").nodes.idxmax()].sort_values("platform").itertuples():
            lines.append(
                f"On {row.platform}, strong scaling used a fixed global workload and reached {row.nodes} nodes "
                f"with {percent(row.strong_efficiency)} efficiency and {row.strong_speedup:.2f} speedup. "
                f"The measured fixed-workload runtime was {row.elapsed_seconds:.3f} s and resource use was "
                f"{row.node_hours:.4f} node-hours."
            )
        lines.append(
            "This is short-run time-to-solution for the fixed workload, not a claim about time-to-convergence."
        )
        (args.root / "S2/reports").mkdir(parents=True, exist_ok=True)
        (args.root / "S2/reports/S2_report.md").write_text("\n".join(lines) + "\n")
        sections += lines + [""]
    else:
        missing.append("S2 measurements")

    if not fault.empty:
        lines = ["## 5.9 Fault resilience and distributed diagnostics", ""]
        for row in fault[fault.scenario != "reference"].itertuples():
            lines.append(
                f"{row.scenario}: detection {row.detection_rate:.3f}, localization {row.localization_accuracy:.3f}, "
                f"supported automatic recovery {row.recovery_success_rate:.3f}, and coherent termination "
                f"{row.coherent_termination:.3f} over {row.repetitions} repetition(s)."
            )
        lines.append(
            "Detection, supported recovery and coherent termination are reported separately. "
            "No elastic rank replacement, exact RNG replay or unmeasured hardware portability is claimed."
        )
        (args.root / "S3/reports").mkdir(parents=True, exist_ok=True)
        (args.root / "S3/reports/S3_report.md").write_text("\n".join(lines) + "\n")
        sections += lines + [""]
    else:
        missing.append("S3 fault measurements")

    if missing:
        sections += ["## Current limitations", "", "Not yet available: " + ", ".join(missing) + ".", ""]
    platforms = (args.root / "shared/configs/platforms.json")
    if platforms.exists():
        config = json.loads(platforms.read_text())
        unavailable = [name for name, value in config.items() if not value["verified"]]
        if unavailable:
            sections += [
                "Unverified HPC platforms: " + ", ".join(unavailable) + ". "
                "Their jobs are prepared but no hardware portability or performance claim is made for them.",
                "",
            ]
    out = args.root / "shared/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "manuscript_sections_5_7_5_9.md").write_text("\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
