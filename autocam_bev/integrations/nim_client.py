"""Submit a trajectory request to an explicitly selected Alpamayo NIM endpoint."""

from __future__ import annotations

import json
import math
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .alpamayo import load_nim_trajectories
from .nim_request import MAX_REQUEST_BYTES, encode_trajectory_request


class _DirectEndpoint(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep camera images and any authorization on the requested endpoint.
        return None


def request_nim_trajectory(
    endpoint: str, payload: dict[str, Any], *, timeout_s: float = 120.0, bearer_token: str | None = None
) -> dict[str, Any]:
    """Send one NIM trajectory inference call and validate the returned artifact."""
    url = urlsplit(endpoint)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.fragment:
        raise ValueError("Supply a complete HTTP(S) endpoint URL without credentials or a fragment.")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("The HTTP timeout must be finite and positive.")
    data = encode_trajectory_request(payload)

    request = Request(endpoint, data, {"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
    if bearer_token is not None:
        if not bearer_token.strip() or any(char.isspace() for char in bearer_token):
            raise ValueError("The bearer token must be one nonempty value.")
        request.add_header("Authorization", f"Bearer {bearer_token}")
    try:
        with build_opener(_DirectEndpoint()).open(request, timeout=timeout_s) as response:
            content = response.read(MAX_REQUEST_BYTES + 1)
    except HTTPError as exc:
        raise OSError(f"Alpamayo NIM returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError) as exc:
        raise OSError("The Alpamayo NIM connection failed or timed out.") from exc
    if len(content) > MAX_REQUEST_BYTES:
        raise ValueError("The Alpamayo response exceeds 128 MiB.")
    try:
        result = json.loads(content)
        if not isinstance(result, dict):
            raise ValueError("Expected a response object.")
        load_nim_trajectories(result)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("The endpoint did not return a valid Alpamayo trajectory response.") from exc
    return result
