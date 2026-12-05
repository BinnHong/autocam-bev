"""Check native optics and timestamped LiDAR geometry without capture assets."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.lidar_reference import fit_lidar_road_plane
from benchmarks.ncf_data import EgoPoses, FrameTiming, NativeClip, lidar_at_camera_time
from benchmarks.ncf_reference import NativeFThetaReference, score_rays
from benchmarks.select_ncf_motion import select_motion_windows


def test_native_reference_retains_even_terms_and_masks_outside_lens():
    camera = {
        "model_type": "ftheta",
        "reference_poly": "PIXELDIST_TO_ANGLE",
        "linear_cde": [1.0, 0.0, 0.0],
        "resolution": [160, 100],
        "principal_point": [75, 60],
        "pixeldist_to_angle_poly": [0, 0.01, 0.00002],
        "max_angle": 0.8,
    }
    reference = NativeFThetaReference(camera)
    rays, angle, valid = reference.rays(np.array([[75, 60], [115, 60], [155, 60]]))
    assert angle == pytest.approx([0.0, 0.432, 0.928])
    assert rays[1] == pytest.approx([math.sin(0.432), 0.0, math.cos(0.432)])
    assert valid.tolist() == [True, True, False]
    assert reference.horizontal_fov_deg == pytest.approx(math.degrees(1.6))
    score = score_rays(reference, reference.approximate_intrinsics(), step=5)
    assert 0 < score["reference_rays"] < (160 // 5) * (100 // 5)
    assert score["reference_rays"] == score["finite_estimates"]
    assert score["overall"]["mean_deg"] < 0.2


def test_lidar_transform_accounts_for_camera_timing_and_camera_to_rig_pose():
    poses = np.zeros((2, 3, 4))
    poses[:, :3, :3] = Rotation.from_rotvec([[0, 0, 0], [0, 0, math.pi / 2]]).as_matrix()
    poses[1, :, 3] = [2.0, 0.0, 0.0]
    timeline = EgoPoses(np.array([0, 200]), poses)

    class Clip:
        rig_from_camera = np.eye(4)
        rig_from_camera[:3, 3] = [0.2, 0.0, 0.0]

        def lidar_points_in_rig(self, sweep_index):
            assert sweep_index == 5
            return np.array([[3.0, 0.0, 0.0]])

    frame = FrameTiming(sweep_index=5, native_index=15, camera_us=100, lidar_us=0)
    assert lidar_at_camera_time(Clip(), frame, timeline)[0] == pytest.approx(
        [math.sqrt(2) - 0.2, -math.sqrt(2), 0.0]
    )
    with pytest.raises(ValueError, match="outside"):
        timeline.at(201)


def test_lidar_reference_reports_fit_quality_in_camera_coordinates():
    x, z = np.meshgrid(np.linspace(-3, 3, 11), np.linspace(5, 25, 11))
    y = 1.4 + 0.02 * x - 0.01 * z
    cloud = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    cloud = np.vstack([cloud, [0, 1.9, 15], [0, 1.4, 50]])
    fit = fit_lidar_road_plane(cloud)
    normal = np.array([0.02, -1, -0.01])
    assert fit.normal_cam == pytest.approx(normal / np.linalg.norm(normal))
    assert fit.height_m == pytest.approx(1.4 / np.linalg.norm(normal))
    assert fit.candidate_count == 122
    assert fit.inlier_count == 121
    assert fit.inlier_rmse_m == pytest.approx(0.0, abs=1e-12)


def test_lidar_timing_checks_independent_sweep_metadata(tmp_path, monkeypatch):
    clip = NativeClip.__new__(NativeClip)
    clip.root = tmp_path
    monkeypatch.setattr(clip, "read_parquet", lambda file, columns: [{"sweep_idx": 4, "spin_center_us": 90}])
    clip.check_lidar_times([FrameTiming(4, 11, 103, 90)])
    with pytest.raises(ValueError, match="disagree"):
        clip.check_lidar_times([FrameTiming(4, 11, 102, 89)])


def test_motion_selection_uses_only_disjoint_contiguous_eligible_sweeps():
    times = np.arange(12) * 100_000
    angles = np.zeros((12, 3))
    angles[2:5, 1] = [1, 6, 1]
    angles[8:11, 2] = [1, 7, 1]
    poses = np.zeros((12, 3, 4))
    poses[:, :3, :3] = Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()
    timeline = EgoPoses(times, poses)
    timings = [FrameTiming(index, index * 3, int(t), int(t)) for index, t in enumerate(times)]
    windows = select_motion_windows(timings, timeline, 3, {1})
    assert windows["pitch"]["sweeps"] == [3, 4, 5]
    assert windows["pitch"]["rig_pitch_range_deg"] == pytest.approx(6)
    assert windows["roll"]["sweeps"] == [7, 8, 9]
    assert windows["roll"]["rig_roll_range_deg"] == pytest.approx(7)
    with pytest.raises(ValueError, match="disjoint"):
        select_motion_windows(timings, timeline, 4, set(range(6, 12)))
