from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    files = []
    excluded = {
        ".git", "raw", "telemetry", "logs", "checkpoints", "__pycache__",
        "manifests", "metrics", "figures", "tables", "reports",
        "hardware_metadata", "dataset_manifests", "numerical_consistency", "tests",
    }
    for source_root in (
        REPO / "mattergen",
        REPO / "installation_scripts",
        REPO / "numerical_results" / "shared" / "jobs",
    ):
        for root, directories, names in os.walk(source_root):
            directories[:] = [name for name in directories if name not in excluded]
            for name in names:
                path = Path(root) / name
                if path.suffix in {".py", ".pbs", ".sbatch", ".yaml", ".yml", ".json"} or name.endswith(".sh"):
                    files.append(path)
    files.sort()
    digest = hashlib.sha256()
    inventory = []
    for path in files:
        relative = str(path.relative_to(REPO))
        content = path.read_bytes()
        digest.update(relative.encode() + b"\0" + content)
        inventory.append({"path": relative, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    output = Path(__import__("os").environ["SOURCE_FINGERPRINT_OUT"])
    output.parent.mkdir(parents=True, exist_ok=True)
    git_dirty = subprocess.check_output(
        ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    output.write_text(
        json.dumps(
            {
                "git_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                "git_dirty_tracked": bool(git_dirty.strip()),
                "git_dirty_paths": [line[3:] for line in git_dirty.splitlines() if line],
                "source_sha256": digest.hexdigest(),
                "file_count": len(inventory),
                "files": inventory,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
