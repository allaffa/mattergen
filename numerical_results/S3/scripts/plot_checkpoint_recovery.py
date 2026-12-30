from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def steps(path: Path) -> list[tuple[float, int, str]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    origin = min(record["time_ns"] for record in records if record.get("event") == "rank_initialized")
    rows = [(0.0, 0, "start")]
    rows += [
        ((record["time_ns"] - origin) / 1e9, int(record["global_step"]), "step")
        for record in records if record.get("event") == "optimizer_step"
    ]
    checkpoints = [
        ((record["time_ns"] - origin) / 1e9, int(record["global_step"]), "checkpoint")
        for record in records if record.get("event") == "checkpoint_saved"
    ]
    if not checkpoints:
        checkpoints = [
            ((record["time_ns"] - origin) / 1e9, int(record["global_step"]), "checkpoint")
            for record in records
            if record.get("event") == "optimizer_step" and int(record["global_step"]) == 50
        ]
    return rows + checkpoints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = sorted((args.root / "reference/telemetry").glob("rank-000000.jsonl"))[0]
    interrupted = sorted((args.root / "interrupted/telemetry").glob("rank-000000.jsonl"))[0]
    restarted = sorted((args.root / "restart/telemetry").glob("rank-000000.jsonl"))[0]
    ref = steps(reference)
    inter = steps(interrupted)
    rest = steps(restarted)
    fig, axes = plt.subplots(3, 1, figsize=(9, 5), sharex=False)
    for ax, rows, label in ((axes[0], ref, "uninterrupted"), (axes[1], inter, "interrupted"), (axes[2], rest, "restart")):
        regular = [row for row in rows if row[2] != "checkpoint"]
        ax.plot([row[0] for row in regular], [row[1] for row in regular], lw=2, color="#147d64" if label != "interrupted" else "#c43d3d")
        for time_s, step, kind in rows:
            if kind == "checkpoint":
                ax.axvline(time_s, color="#e0a11a", linestyle="--")
                ax.scatter([time_s], [step], color="#e0a11a", zorder=3)
        ax.set_ylabel("global step")
        ax.set_title(label)
    axes[2].set_xlabel("runtime within allocation (s)")
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "S3_2_recovery_timeline.png", dpi=300)
    fig.savefig(args.out / "S3_2_recovery_timeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
