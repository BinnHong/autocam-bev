"""Score a saved Alpamayo NIM response using measured future ego poses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from .integrations.nim_evaluation import evaluate_nim_response
from .json_io import write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response", type=Path, required=True, help="Saved canonical NIM trajectory response JSON.")
    parser.add_argument("--reference", type=Path, required=True, help="Prediction timestamp and measured ego poses JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the trajectory score report.")
    parser.add_argument("--max-pose-gap-us", type=int, default=200_000,
                        help="Largest pose interval used for interpolation (default 200000 µs).")
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in {args.response.resolve(), args.reference.resolve()}:
            raise ValueError("The score report must differ from the response and reference paths.")
        response = args.response.read_bytes()
        reference = args.reference.read_bytes()
        report = evaluate_nim_response(json.loads(response), json.loads(reference), max_pose_gap_us=args.max_pose_gap_us)
        report["response_sha256"] = hashlib.sha256(response).hexdigest()
        report["reference_sha256"] = hashlib.sha256(reference).hexdigest()
        write_json(args.output, report)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        print(f"Could not score Alpamayo NIM response: {exc}", file=sys.stderr)
        return 1
    print(f"Saved Alpamayo trajectory scores to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
