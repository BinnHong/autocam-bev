"""Convert a local synchronized capture into an Alpamayo NIM request file."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .integrations.nim_capture import prepare_trajectory_request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="Timestamped capture manifest JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Destination of the local request JSON.")
    parser.add_argument("--max-frame-skew-us", type=int, default=20_000,
                        help="Allowed deviation from each nominal 100 ms camera slot (default 20000 µs).")
    parser.add_argument("--max-pose-gap-us", type=int, default=200_000,
                        help="Largest pose interval used for interpolation (default 200000 µs).")
    args = parser.parse_args(argv)
    try:
        cameras, frames = prepare_trajectory_request(
            args.capture, args.output,
            max_frame_skew_us=args.max_frame_skew_us, max_pose_gap_us=args.max_pose_gap_us,
        )
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"Could not prepare Alpamayo NIM request: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {cameras}-camera Alpamayo request with {frames} frames per camera to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
