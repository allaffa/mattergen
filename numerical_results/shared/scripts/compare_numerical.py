from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


FIELDS = {
    "loss": (1.0e-3, 1.0e-5),
    "gradient_norm": (1.0e-3, 1.0e-5),
    "parameter_update_norm": (1.0e-2, 1.0e-8),
    "parameter_checksum": (1.0e-3, 1.0e-2),
}


def close(actual: float, expected: float, rtol: float, atol: float) -> bool:
    return math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)


def load_platform(root: Path) -> dict:
    records = []
    for path in root.glob("**/telemetry/rank-000000.jsonl"):
        records.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    steps = [row for row in records if row.get("event") == "optimizer_step"]
    if not steps:
        raise ValueError(f"no numerical optimizer step in {root}")
    return max(steps, key=lambda row: row["global_step"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("numerical_results/shared/numerical_consistency"))
    parser.add_argument("--reference", default="aurora")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    values = {}
    for platform in ("frontier", "aurora", "perlmutter"):
        directory = args.root / platform
        if directory.exists():
            try:
                values[platform] = load_platform(directory)
            except ValueError:
                pass
    if args.reference not in values:
        raise RuntimeError(f"reference platform {args.reference} has no completed result")
    reference = values[args.reference]
    comparisons = []
    for platform, actual in values.items():
        row = {"platform": platform}
        for field, (rtol, atol) in FIELDS.items():
            expected_value, actual_value = float(reference[field]), float(actual[field])
            row[field] = actual_value
            row[f"{field}_absolute_difference"] = abs(actual_value - expected_value)
            row[f"{field}_relative_difference"] = abs(actual_value - expected_value) / max(abs(expected_value), atol)
            row[f"{field}_within_tolerance"] = close(actual_value, expected_value, rtol, atol)
        row["consistent"] = all(row[f"{field}_within_tolerance"] for field in FIELDS)
        comparisons.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "numerical_consistency.json").write_text(
        json.dumps(
            {
                "reference": args.reference,
                "tolerances": {name: {"rtol": pair[0], "atol": pair[1]} for name, pair in FIELDS.items()},
                "missing_platforms": sorted({"frontier", "aurora", "perlmutter"} - set(values)),
                "comparisons": comparisons,
                "component_losses": {platform: value["loss_metrics"] for platform, value in values.items()},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
