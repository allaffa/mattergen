from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


COLORS = {"frontier": "#c43d3d", "aurora": "#147d64", "perlmutter": "#3666a6"}


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=300)
    fig.savefig(out / f"{stem}.pdf")
    plt.close(fig)


def plot_s1(data: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for platform, group in data.groupby("platform"):
        group = group.sort_values("nodes")
        base = group.iloc[0]
        lower = group.atoms_per_second - group.atoms_per_second_min
        upper = group.atoms_per_second_max - group.atoms_per_second
        ax.errorbar(group.nodes, group.atoms_per_second, yerr=[lower, upper], fmt="o-",
                    color=COLORS.get(platform, None), label=platform.title(), capsize=3)
        ideal = base.atoms_per_second * group.nodes / base.nodes
        ax.plot(group.nodes, ideal, "--", color=COLORS.get(platform, None), alpha=0.45)
    ax.set(xscale="log", yscale="log", xlabel="compute nodes (log$_2$)", ylabel="atoms / second")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    save(fig, out, "S1_1_atomic_throughput")

    fig, ax = plt.subplots(figsize=(7, 5))
    for platform, group in data.groupby("platform"):
        group = group.sort_values("nodes")
        ax.plot(group.nodes, 100 * group.weak_atom_efficiency, "o-", label=platform.title(),
                color=COLORS.get(platform, None))
    ax.axhline(100, color="black", linestyle="--", linewidth=1)
    ax.set(xscale="log", xlabel="compute nodes (log$_2$)", ylabel="weak-scaling efficiency (%)")
    ax.legend()
    save(fig, out, "S1_2_weak_efficiency")

    fig, ax = plt.subplots(figsize=(7, 5))
    for platform, group in data.groupby("platform"):
        group = group.sort_values("nodes")
        ax.plot(group.nodes, group.mean_step_seconds, "o-", label=platform.title(),
                color=COLORS.get(platform, None))
    ax.set(xscale="log", xlabel="compute nodes (log$_2$)", ylabel="mean measured optimizer-step time (s)")
    ax.legend()
    save(fig, out, "S1_3_step_time")

    metrics = data[[
        "platform", "nodes", "physical_accelerator_packages", "logical_accelerator_devices",
        "ranks", "local_batch_size", "global_batch_size", "atoms_per_optimizer_step",
        "mean_step_seconds", "atoms_per_second", "edges_per_second",
        "weak_time_efficiency", "weak_atom_efficiency", "weak_edge_efficiency",
        "peak_device_memory_bytes", "peak_host_memory_bytes", "node_hours",
        "allocated_node_hours", "trials",
    ]].sort_values(["platform", "nodes"])
    metrics.to_csv(out.parent / "tables/S1_weak_scaling.csv", index=False)
    metrics.to_latex(out.parent / "tables/S1_weak_scaling.tex", index=False, escape=True, float_format="%.3f")


def plot_workload(root: Path, out: Path) -> None:
    rows = []
    for manifest_path in root.glob("S1/**/job_manifest.json"):
        manifest = json.loads(manifest_path.read_text())
        if int(manifest.get("measured_steps", 0)) < 100:
            continue
        for rank_path in (manifest_path.parent / "telemetry").glob("rank-*.jsonl"):
            for line in rank_path.read_text().splitlines():
                record = json.loads(line)
                if record.get("event") == "optimizer_step" and record.get("phase") == "measurement":
                    rows.append({
                        "platform": manifest["platform"], "nodes": int(manifest["nodes"]),
                        "atoms": int(record["atoms"]), "edges": int(record["edges"]),
                        "elapsed_seconds": float(record["elapsed_seconds"]),
                    })
    if not rows:
        return
    data = pd.DataFrame(rows)
    selected = sorted(data.nodes.unique())
    if len(selected) > 4:
        selected = selected[:2] + selected[-2:]
    data = data[data.nodes.isin(selected)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ("atoms", "edges", "elapsed_seconds")):
        sns.boxplot(data, x="nodes", y=metric, hue="platform", ax=ax, showfliers=False)
        ax.set_xlabel("compute nodes")
    axes[0].set_ylabel("atoms per rank per step")
    axes[1].set_ylabel("graph edges per rank per step")
    axes[2].set_ylabel("rank step time (s)")
    save(fig, out, "S1_4_workload_distribution")


def plot_s2(data: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for platform, group in data.groupby("platform"):
        group = group.sort_values("nodes")
        color = COLORS.get(platform, None)
        axes[0, 0].plot(group.nodes, group.strong_speedup, "o-", label=platform.title(), color=color)
        ideal = group.ranks / group.ranks.min()
        axes[0, 0].plot(group.nodes, ideal, "--", color=color, alpha=0.45)
        axes[0, 1].plot(group.nodes, 100 * group.strong_efficiency, "o-", label=platform.title(), color=color)
        axes[1, 0].plot(group.nodes, group.elapsed_seconds, "o-", label=platform.title(), color=color)
        axes[1, 1].plot(group.nodes, group.node_hours, "o-", label=platform.title(), color=color)
    axes[0, 0].set(xscale="log", xlabel="compute nodes", ylabel="speedup")
    axes[0, 1].set(xscale="log", xlabel="compute nodes", ylabel="strong-scaling efficiency (%)")
    axes[0, 1].axhline(100, color="black", linestyle="--", linewidth=1)
    axes[1, 0].set(xscale="log", xlabel="compute nodes", ylabel="fixed-workload runtime (s)")
    axes[1, 1].set(xscale="log", xlabel="compute nodes", ylabel="node-hours")
    for ax in axes.flat:
        ax.legend()
    save(fig, out, "S2_scaling")
    metrics = data[[
        "platform", "nodes", "ranks", "global_batch_size", "local_batch_size",
        "atoms_per_optimizer_step", "edges_per_optimizer_step", "elapsed_seconds",
        "mean_step_seconds", "atoms_per_second", "edges_per_second",
        "strong_speedup", "strong_efficiency", "node_hours", "allocated_node_hours",
        "trials",
    ]].sort_values(["platform", "nodes"])
    metrics.to_csv(out.parent / "tables/S2_strong_scaling.csv", index=False)
    metrics.to_latex(out.parent / "tables/S2_strong_scaling.tex", index=False, escape=True, float_format="%.3f")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("numerical_results"))
    args = parser.parse_args()
    sns.set_theme(style="whitegrid", context="paper")
    data = pd.read_csv(args.metrics)
    for experiment in ("S1", "S2"):
        subset = data[data.experiment == experiment]
        if subset.empty:
            continue
        out = args.root / experiment / "figures"
        (args.root / experiment / "tables").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        if experiment == "S1":
            plot_s1(subset, out)
            plot_workload(args.data_root, out)
        else:
            plot_s2(subset, out)


if __name__ == "__main__":
    main()
