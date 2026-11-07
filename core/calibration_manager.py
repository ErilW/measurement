"""Calibration profile management for hole metrology.

Manages calibration profiles containing intrinsic camera parameters (K, D)
and planar homography (H) for specific working-height / resolution combinations.
Profiles are persisted as individual JSON files in data/calibrations/.
"""

import json
import uuid
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, List

import numpy as np


@dataclass
class CalibrationProfile:
    """A single calibration profile for one working height + resolution."""

    profile_id: str  # UUID hex 8 chars
    height_label: str  # e.g. "25cm", "30cm" — user typed
    resolution_w: int
    resolution_h: int
    # Intrinsic
    camera_matrix: Optional[list] = None  # 3x3 nested list (JSON-serializable)
    dist_coeffs: Optional[list] = None  # flat list
    intrinsic_rms: float = 0.0
    num_views: int = 0
    # Planar
    H: Optional[list] = None  # 3x3 nested list
    H_inv: Optional[list] = None
    coordinate_domain: str = "undistorted"  # Pixel domain consumed by H
    planar_fit_rmse: float = 0.0
    planar_cv_rmse: float = 0.0
    planar_inliers: int = 0
    planar_total: int = 0
    scale_mm_per_px: float = 0.0
    # Meta
    created_at: str = ""
    notes: str = ""


class CalibrationManager:
    """Create, load, save, delete, and query calibration profiles."""

    def __init__(self, data_dir: Path) -> None:
        """Initialise the manager.

        Args:
            data_dir: Root data folder, e.g. ``skripsi/data``.
        """
        self.cal_dir: Path = data_dir / "calibrations"
        self.cal_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def new_profile(
        self,
        height_label: str,
        resolution_w: int,
        resolution_h: int,
    ) -> CalibrationProfile:
        """Create a new empty profile with a generated ID and timestamp.

        Args:
            height_label: User-provided label such as ``"25cm"``.
            resolution_w: Image width in pixels.
            resolution_h: Image height in pixels.

        Returns:
            A new :class:`CalibrationProfile` instance (not yet saved).
        """
        profile_id = uuid.uuid4().hex[:8]
        created_at = datetime.now().isoformat(timespec="seconds")
        return CalibrationProfile(
            profile_id=profile_id,
            height_label=height_label,
            resolution_w=resolution_w,
            resolution_h=resolution_h,
            created_at=created_at,
        )

    def save_profile(self, profile: CalibrationProfile) -> Path:
        """Save *profile* to a JSON file.

        Numpy arrays stored in ``camera_matrix``, ``dist_coeffs``, ``H``,
        or ``H_inv`` are converted to nested Python lists before
        serialisation.

        Args:
            profile: The profile to persist.

        Returns:
            Absolute path to the written JSON file.
        """
        data = asdict(profile)

        # Ensure numpy arrays are converted to plain lists.
        for key in ("camera_matrix", "dist_coeffs", "H", "H_inv"):
            val = data.get(key)
            if isinstance(val, np.ndarray):
                data[key] = val.tolist()

        path = self.cal_dir / f"{profile.profile_id}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        return path

    def load_profile(self, profile_id: str) -> Optional[CalibrationProfile]:
        """Load a single profile by its ID.

        Args:
            profile_id: 8-character hex identifier.

        Returns:
            The loaded :class:`CalibrationProfile`, or ``None`` if the file
            does not exist or cannot be parsed.
        """
        path = self.cal_dir / f"{profile_id}.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data: dict = json.load(fh)
            return CalibrationProfile(**data)
        except (json.JSONDecodeError, TypeError):
            return None

    def list_profiles(self) -> List[CalibrationProfile]:
        """Return all saved profiles sorted by ``created_at`` descending."""
        profiles: List[CalibrationProfile] = []
        for json_path in self.cal_dir.glob("*.json"):
            try:
                with open(json_path, "r", encoding="utf-8") as fh:
                    data: dict = json.load(fh)
                profiles.append(CalibrationProfile(**data))
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
        profiles.sort(key=lambda p: p.created_at, reverse=True)
        return profiles

    def find_profile(
        self,
        height_label: str,
        resolution_w: int,
        resolution_h: int,
    ) -> Optional[CalibrationProfile]:
        """Find the first profile matching the given height and resolution.

        Args:
            height_label: Height label to match.
            resolution_w: Width to match.
            resolution_h: Height to match.

        Returns:
            Matching :class:`CalibrationProfile` or ``None``.
        """
        for profile in self.list_profiles():
            if (
                profile.height_label == height_label
                and profile.resolution_w == resolution_w
                and profile.resolution_h == resolution_h
            ):
                return profile
        return None

    def delete_profile(self, profile_id: str) -> bool:
        """Delete the profile JSON file.

        Args:
            profile_id: 8-character hex identifier.

        Returns:
            ``True`` if the file was deleted, ``False`` if it did not exist.
        """
        path = self.cal_dir / f"{profile_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Numpy helpers
    # ------------------------------------------------------------------

    def get_K(self, profile: CalibrationProfile) -> Optional[np.ndarray]:
        """Return the camera matrix as a ``np.float64`` 3×3 array.

        Returns:
            The camera matrix, or ``None`` if not set.
        """
        if profile.camera_matrix is None:
            return None
        return np.array(profile.camera_matrix, dtype=np.float64).reshape(3, 3)

    def get_D(self, profile: CalibrationProfile) -> Optional[np.ndarray]:
        """Return distortion coefficients as a ``np.float64`` 1-D array.

        Returns:
            The distortion vector, or ``None`` if not set.
        """
        if profile.dist_coeffs is None:
            return None
        return np.array(profile.dist_coeffs, dtype=np.float64).ravel()

    def get_H(self, profile: CalibrationProfile) -> Optional[np.ndarray]:
        """Return the homography matrix as a ``np.float64`` 3×3 array.

        Returns:
            The homography, or ``None`` if not set.
        """
        if profile.H is None:
            return None
        return np.array(profile.H, dtype=np.float64).reshape(3, 3)

    def get_H_inv(self, profile: CalibrationProfile) -> Optional[np.ndarray]:
        """Return the inverse homography as a ``np.float64`` 3×3 array.

        Returns:
            The inverse homography, or ``None`` if not set.
        """
        if profile.H_inv is None:
            return None
        return np.array(profile.H_inv, dtype=np.float64).reshape(3, 3)
