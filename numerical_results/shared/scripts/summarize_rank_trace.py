from __future__ import annotations

import argparse
import collections
from datetime import datetime
from pathlib import Path
import re


LINE = re.compile(
    r"^(?P<time>\S+) rank=(?P<rank>\d+) pid=\d+ host=\S+ stage=(?P<stage>\w+)"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    latest: dict[int, tuple[datetime, str]] = {}
    first: dict[str, datetime] = {}
    for line in args.trace.read_text().splitlines():
        match = LINE.match(line)
        if match is None:
            continue
        stamp = datetime.fromisoformat(match.group("time"))
        rank = int(match.group("rank"))
        stage = match.group("stage")
        latest[rank] = max(latest.get(rank, (stamp, stage)), (stamp, stage))
        first.setdefault(stage, stamp)
        first[stage] = min(first[stage], stamp)
    print(f"ranks={len(latest)}")
    counts = collections.Counter(stage for _, stage in latest.values())
    for stage, count in counts.most_common():
        print(f"{stage}: {count}")
    print("first_seen:")
    for stage, stamp in sorted(first.items(), key=lambda item: item[1]):
        print(f"{stamp.isoformat()} {stage}")


if __name__ == "__main__":
    main()
