"""Run an Alpamayo request and save its validated trajectory response."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .integrations.nim_client import request_nim_trajectory
from .integrations.nim_request import MAX_REQUEST_BYTES
from .json_io import write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Full trajectory inference URL, including /v1/infer.")
    parser.add_argument("--request", type=Path, required=True, help="Canonical request JSON, including ego history.")
    parser.add_argument("--output", type=Path, required=True, help="Destination of the validated response JSON.")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--token-env", help="Optional environment variable containing the endpoint's bearer token.")
    args = parser.parse_args(argv)

    try:
        if args.request.resolve() == args.output.resolve():
            raise ValueError("The request and response paths must differ.")
        token = None
        if args.token_env:
            token = os.environ.get(args.token_env)
            if not token:
                raise ValueError(f"The environment variable {args.token_env} is empty or unset.")
        with args.request.open("rb") as stream:
            raw = stream.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("The request file exceeds the NIM 128 MiB body limit.")
        result = request_nim_trajectory(args.endpoint, json.loads(raw), timeout_s=args.timeout_s, bearer_token=token)
        write_json(args.output, result)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Could not query Alpamayo NIM: {exc}", file=sys.stderr)
        return 1
    print(f"Saved Alpamayo NIM trajectory response to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
