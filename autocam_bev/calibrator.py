"""Public single- and multi-frame AutoCam-BEV calibration interface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch

from .camera_model import CalibrationResult, DistortionModel
from .calibration.evidence import _parameter_sources, _weighted_median
from .calibration.foundation import FoundationModels
from .calibration.frames import load_calibration_frames
from .calibration.multiframe import calibrate_sequence
from .calibration.single import calibrate_image
from .calibration.types import CalibrationArtifacts, CalibratorConfig, MultiFrameCalibrationReport


class AutoCameraCalibrator:
    """Automatic single- or multi-frame camera intrinsic and extrinsic calibrator."""

    def __init__(self, config: Optional[CalibratorConfig] = None) -> None:
        self.config = config or CalibratorConfig()
        self._models = FoundationModels(self.config.device)

    @property
    def device(self) -> torch.device:
        return self._models.device

    @device.setter
    def device(self, value: torch.device) -> None:
        self._models.device = value

    def calibrate_from_path(
        self,
        image_path: Union[str, Path],
        return_artifacts: bool = False,
    ) -> Union[CalibrationResult, CalibrationArtifacts]:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image at {image_path}")
        return self.calibrate(bgr, return_artifacts=return_artifacts)

    def calibrate_frames(
        self,
        frames_bgr: list[np.ndarray],
        camera_model: Optional[DistortionModel] = None,
        principal_point_xy: Optional[Tuple[float, float]] = None,
        known_distortion: Optional[Tuple[float, ...]] = None,
        longitudinal_offset_m: Optional[float] = None,
        known_hfov_deg: Optional[float] = None,
        known_height_m: Optional[float] = None,
        _force_multiframe_engine: bool = False,
    ) -> MultiFrameCalibrationReport:
        """Infer locked camera parameters from a variable number of frames (N >= 1), supporting
        measured optical center `principal_point_xy=(cx, cy)` and wide-angle `f_theta` lenses.
        """
        if not frames_bgr:
            raise ValueError("frames_bgr must contain at least 1 image.")

        cam_model = camera_model or self.config.camera_model
        pp_xy = principal_point_xy if principal_point_xy is not None else self.config.principal_point_xy
        dist_override = known_distortion if known_distortion is not None else self.config.known_distortion

        if (
            len(frames_bgr) == 1
            and not _force_multiframe_engine
            and cam_model != "f_theta"
            and pp_xy is None
            and dist_override is None
        ):
            art = self.calibrate(
                frames_bgr[0],
                camera_model=cam_model,
                longitudinal_offset_m=longitudinal_offset_m,
                known_hfov_deg=known_hfov_deg,
                known_height_m=known_height_m,
                return_artifacts=True,
            )
            assert isinstance(art, CalibrationArtifacts)
            art.result.diagnostics.num_frames_used = 1
            art.result.diagnostics.representative_frame_index = 0
            return MultiFrameCalibrationReport(
                calibration=art.result,
                representative_frame_bgr=frames_bgr[0],
                representative_index=0,
                representative_artifacts=art,
                per_frame_results=[art.result],
            )


        return calibrate_sequence(
            self.config,
            self._models,
            frames_bgr,
            cam_model=cam_model,
            pp_xy=pp_xy,
            dist_override=dist_override,
            longitudinal_offset_m=longitudinal_offset_m,
            known_hfov_deg=known_hfov_deg,
            known_height_m=known_height_m,
        )

    def calibrate(
        self,
        image_bgr: np.ndarray,
        camera_model: Optional[DistortionModel] = None,
        principal_point_xy: Optional[Tuple[float, float]] = None,
        known_distortion: Optional[Tuple[float, ...]] = None,
        longitudinal_offset_m: Optional[float] = None,
        known_hfov_deg: Optional[float] = None,
        known_height_m: Optional[float] = None,
        return_artifacts: bool = False,
    ) -> Union[CalibrationResult, CalibrationArtifacts]:
        """Infer full camera intrinsics + extrinsics from a single front-facing BGR image."""
        cam_model = camera_model or self.config.camera_model
        pp_xy = principal_point_xy if principal_point_xy is not None else self.config.principal_point_xy
        dist_override = known_distortion if known_distortion is not None else self.config.known_distortion

        if cam_model == "f_theta" or pp_xy is not None or dist_override is not None:
            rep = self.calibrate_frames(
                [image_bgr],
                camera_model=cam_model,
                principal_point_xy=pp_xy,
                known_distortion=dist_override,
                longitudinal_offset_m=longitudinal_offset_m,
                known_hfov_deg=known_hfov_deg,
                known_height_m=known_height_m,
                _force_multiframe_engine=True,
            )
            return rep.representative_artifacts if return_artifacts else rep.calibration


        return calibrate_image(
            self.config,
            self._models,
            image_bgr,
            cam_model=cam_model,
            longitudinal_offset_m=longitudinal_offset_m,
            known_hfov_deg=known_hfov_deg,
            known_height_m=known_height_m,
            return_artifacts=return_artifacts,
        )
