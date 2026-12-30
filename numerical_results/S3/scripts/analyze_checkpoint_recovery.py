from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch


def inspect(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu")
    state = payload["state_dict"]
    return {
        "path": str(path),
        "epoch": int(payload.get("epoch", -1)),
        "batch_idx": int(payload.get("batch_idx", -1)),
        "global_step": int(payload.get("global_step", 0)),
        "optimizer_present": bool(payload.get("optimizer_states")),
        "scheduler_states": len(payload.get("scheduler_states", [])),
        "parameter_tensors": len(state),
        "checkpoint_bytes": path.stat().st_size,
        "state_checksum": float(sum(value.detach().double().sum().item() for value in state.values() if value.is_floating_point())),
        "state": state,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    interrupted = inspect(args.root / "interrupted/raw/checkpoints/last.ckpt")
    restarted = inspect(args.root / "restart/raw/checkpoints/last.ckpt")
    reference = inspect(args.root / "reference/raw/checkpoints/last.ckpt")
    common = set(interrupted.pop("state")) & set(restarted["state"]) & set(reference["state"])
    restarted_state = restarted.pop("state")
    reference_state = reference.pop("state")
    diffs = [torch.max(torch.abs(restarted_state[name] - reference_state[name])).item() for name in common]
    l2 = sum(torch.sum((restarted_state[name] - reference_state[name]).double() ** 2).item() for name in common) ** 0.5
    result = {
        "interrupted": interrupted,
        "restarted": restarted,
        "reference": reference,
        "completed_steps_before_interruption": 65,
        "preserved_steps": interrupted["global_step"],
        "lost_steps": 65 - interrupted["global_step"],
        "preserved_progress": interrupted["global_step"] / 65,
        "restart_target_steps": 100,
        "restarted_global_step": restarted["global_step"],
        "max_parameter_absolute_difference": max(diffs),
        "parameter_l2_difference": l2,
        "state_exact_after_restart": max(diffs) == 0.0,
        "sampler_state_preserved": False,
        "rng_state_preserved": False,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "checkpoint_recovery.json").write_text(json.dumps(result, indent=2) + "\n")
    table = pd.DataFrame([
        {
            "platform": "aurora",
            "completed_steps_before_interruption": 65,
            "checkpoint_steps": interrupted["global_step"],
            "lost_steps": result["lost_steps"],
            "preserved_progress": result["preserved_progress"],
            "restart_global_step": restarted["global_step"],
            "max_parameter_absolute_difference": result["max_parameter_absolute_difference"],
            "optimizer_restored": interrupted["optimizer_present"],
            "scheduler_restored": interrupted["scheduler_states"] > 0,
            "rng_state_preserved": False,
            "sampler_state_preserved": False,
        }
    ])
    table.to_csv(args.out / "checkpoint_recovery.csv", index=False)
    table.to_latex(args.out / "checkpoint_recovery.tex", index=False, escape=True, float_format="%.4g")


if __name__ == "__main__":
    main()
