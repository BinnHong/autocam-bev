"""Decode the documented Alpamayo NIM trajectory response offline."""

import json
import math

import numpy as np
import pytest

from autocam_bev import CameraExtrinsics, CameraIntrinsics, CalibrationResult
from autocam_bev.overlay import render_trajectory_overlay
from autocam_bev.trajectory import load_trajectories


def _response():
    forward = np.arange(1.0, 65.0) / 2.0
    xyz = np.column_stack([forward, np.zeros(64), np.full(64, 0.2)])
    angle = math.radians(18)
    rotation = [
        [math.cos(angle), -math.sin(angle), 0],
        [math.sin(angle), math.cos(angle), 0],
        [0, 0, 1],
    ]
    return {
        "task": "trajectory",
        "num_samples": 2,
        "num_points": 64,
        "time_step": 0.1,
        "duration": 6.4,
        "pred_trajectories": np.stack([xyz, xyz + [0, 2.1, 0]]).tolist(),
        "pred_rotations": [[rotation] * 64, [rotation] * 64],
        "metrics": {"reasoning_texts": ["first sample", "second sample"]},
    }


def test_nim_response_tracks_heading_and_time_through_bev_rendering(tmp_path):
    path = tmp_path / "response.json"
    path.write_text(json.dumps(_response()))
    first, second = load_trajectories(path)
    assert first.timestamps_s[[0, -1]].tolist() == pytest.approx([0.1, 6.4])
    assert second.xy[10].tolist() == pytest.approx([5.5, 2.1])
    assert second.reasoning_trace == "second sample"
    assert first.densify(0.2).yaw_rad[10] == pytest.approx(math.radians(18))

    intr = CameraIntrinsics.from_fov(640, 480, 75.0)
    calib = CalibrationResult(intr, CameraExtrinsics(height_m=1.52, pitch_down_deg=4.0))
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    rendered = render_trajectory_overlay(image, calib, [first, second], draw_ground_grid=False)
    assert rendered.shape == image.shape
    assert np.count_nonzero(rendered) > 0


@pytest.mark.parametrize("key,value,match", [
    ("num_points", 63, "metadata"),
    ("duration", 6.8, "duration"),
    ("pred_rotations", [], "pred_rotations"),
])
def test_nim_response_rejects_mismatched_schema(key, value, match):
    payload = _response()
    payload[key] = value
    with pytest.raises(ValueError, match=match):
        load_trajectories(payload)


def test_nim_response_rejects_an_overflowed_implicit_duration():
    payload = _response()
    payload.pop("duration")
    payload["time_step"] = 1e307
    with pytest.raises(ValueError, match="duration"):
        load_trajectories(payload)


def _request():
    return {
        "task": "trajectory",
        "camera_order": ["front_wide", "front_tele"],
        "num_frames_per_camera": 2,
        "images": ["ZGF0YQ=="] * 4,
        "egomotion": {
            "ego_history_xyz": [[i - 15, 0, 0] for i in range(16)],
            "ego_history_rot": [[1.0, 0.0, 0.0, 0.0]] * 15 + [np.eye(3).tolist()],
        },
    }


def test_nim_query_cli_posts_and_saves_the_validated_response(tmp_path, monkeypatch):
    from io import BytesIO

    from autocam_bev.integrations import nim_client
    from autocam_bev.nim_cli import main

    response = _response()
    request = _request()
    calls = []

    class Endpoint:
        def open(self, outgoing, timeout):
            calls.append(outgoing)
            assert outgoing.full_url == "https://nim.test/v1/infer"
            assert outgoing.method == "POST"
            assert outgoing.get_header("Authorization") == "Bearer temporary-test-token"
            assert json.loads(outgoing.data) == request
            assert timeout == 4
            return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(nim_client, "build_opener", lambda *handlers: Endpoint())
    monkeypatch.setenv("TEST_NIM_TOKEN", "temporary-test-token")
    inputs = tmp_path / "request.json"
    output = tmp_path / "output.json"
    inputs.write_text(json.dumps(request))
    args = [
        "--endpoint", "https://nim.test/v1/infer", "--request", str(inputs),
        "--output", str(output), "--timeout-s", "4", "--token-env", "TEST_NIM_TOKEN",
    ]
    assert main(args) == 0
    assert len(calls) == 1
    assert load_trajectories(output)[1].reasoning_trace == "second sample"

    previous = output.read_bytes()
    request["egomotion"]["ego_history_xyz"][-1] = [2, 0, 0]
    inputs.write_text(json.dumps(request))
    assert main(args) == 1
    assert len(calls) == 1 and output.read_bytes() == previous


def test_nim_request_rejects_camera_alias_duplicates_and_invalid_responses(monkeypatch):
    from io import BytesIO

    from autocam_bev.integrations import nim_client
    from autocam_bev.integrations.nim_request import validate_trajectory_request

    request = _request()
    bad = {**request, "camera_order": ["front_wide", "camera_front_wide_120fov"]}
    with pytest.raises(ValueError, match="duplicate"):
        validate_trajectory_request(bad)

    class InvalidEndpoint:
        def open(self, outgoing, timeout):
            return BytesIO(b'{"task":"grounding"}')

    monkeypatch.setattr(nim_client, "build_opener", lambda *handlers: InvalidEndpoint())
    with pytest.raises(ValueError, match="did not return a valid"):
        nim_client.request_nim_trajectory("https://nim.test/v1/infer", request)
