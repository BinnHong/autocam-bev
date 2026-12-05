"""Check camera ordering, timeline alignment and ego-coordinate conversion for NIM."""

import base64
import json
import math

import numpy as np
from PIL import Image
import pytest

from autocam_bev.integrations.nim_request import encode_trajectory_request
from autocam_bev.nim_prepare_cli import main


def _rotation_about_z(yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]


@pytest.fixture
def capture(tmp_path):
    prediction_us = 1_800_000_000_000_000
    cameras = []
    for camera_index, (name, skew_us) in enumerate((("front_wide", 0), ("front_tele", -7000))):
        frames = []
        for frame_index, offset_us in enumerate((-100_000, 0)):
            file_name = f"{camera_index}_{frame_index}.png"
            Image.new("RGB", (4, 3), (camera_index, frame_index, 0)).save(tmp_path / file_name)
            frames.append({"timestamp_us": prediction_us + offset_us + skew_us, "path": file_name})
        cameras.append({"name": name, "frames": frames})

    poses = []
    for offset_us in range(-1_550_000, 50_001, 100_000):
        offset_s = offset_us / 1e6
        poses.append({
            "timestamp_us": prediction_us + offset_us,
            "xyz_world_m": [45, 75 + 4 * offset_s, 2],
            "rotation_world_from_ego": _rotation_about_z(math.pi / 2 + 0.2 * offset_s),
        })
    return {"prediction_timestamp_us": prediction_us, "cameras": cameras, "ego_poses": poses}


def test_prepared_request_preserves_encoded_frames_and_interpolates_ego_history(tmp_path, capture):
    manifest = tmp_path / "capture.json"
    manifest.write_text(json.dumps(capture))
    output = tmp_path / "request.json"
    args = ["--capture", str(manifest), "--output", str(output)]
    assert main(args) == 0
    first = output.read_bytes()
    request = json.loads(first)
    assert first == encode_trajectory_request(request)
    assert request["camera_order"] == ["front_wide", "front_tele"]
    assert request["num_frames_per_camera"] == 2
    raw_images = [base64.b64decode(image.split(",", 1)[1]) for image in request["images"]]
    expected_paths = [frame["path"] for camera in capture["cameras"] for frame in camera["frames"]]
    assert raw_images == [(tmp_path / path).read_bytes() for path in expected_paths]

    history = request["egomotion"]
    first_axis = np.linspace(-6.0, 0.0, 16)
    np.testing.assert_allclose(history["ego_history_xyz"], np.column_stack((first_axis, np.zeros((16, 2)))), atol=1e-12)
    np.testing.assert_allclose(history["ego_history_rot"][0], _rotation_about_z(-0.3), atol=1e-12)
    assert history["ego_history_rot"][-1] == np.eye(3).tolist()
    assert main(args) == 0 and output.read_bytes() == first


@pytest.mark.parametrize("invalid,match", [
    ("future", "after the prediction"),
    ("duplicate_timestamp", "increasing capture order"),
    ("camera_skew", "camera time tolerance"),
    ("dimensions", "identical dimensions"),
    ("pose_gap", "pose gap"),
    ("pose_coverage", "must cover"),
    ("rotation", "proper 3×3 rotation"),
])
def test_invalid_capture_does_not_replace_an_existing_request(tmp_path, capture, invalid, match, capsys):
    frames = capture["cameras"][0]["frames"]
    if invalid == "future":
        frames[-1]["timestamp_us"] += 1
    elif invalid == "duplicate_timestamp":
        frames[-1]["timestamp_us"] = frames[0]["timestamp_us"]
    elif invalid == "camera_skew":
        frames[0]["timestamp_us"] -= 25_000
    elif invalid == "dimensions":
        Image.new("RGB", (6, 3)).save(tmp_path / frames[-1]["path"])
    elif invalid == "pose_gap":
        del capture["ego_poses"][4:7]
    elif invalid == "pose_coverage":
        capture["ego_poses"].pop()
    else:
        capture["ego_poses"][0]["rotation_world_from_ego"][2][2] = -1

    manifest = tmp_path / "capture.json"
    manifest.write_text(json.dumps(capture))
    output = tmp_path / "request.json"
    output.write_bytes(b"existing request")
    assert main(["--capture", str(manifest), "--output", str(output)]) == 1
    assert match in capsys.readouterr().err
    assert output.read_bytes() == b"existing request"


def test_prepared_request_cannot_overwrite_an_input_image(tmp_path, capture):
    manifest = tmp_path / "capture.json"
    manifest.write_text(json.dumps(capture))
    image = tmp_path / capture["cameras"][0]["frames"][0]["path"]
    prior = image.read_bytes()
    assert main(["--capture", str(manifest), "--output", str(image)]) == 1
    assert image.read_bytes() == prior
