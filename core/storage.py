"""Measurement result storage for hole metrology.

Every inspection run is persisted as an individual JSON file **and** appended
to a master CSV (``all_measurements.csv``).  The module provides filtering,
aggregate statistics, and CSV export.
"""

import csv
import json
import uuid
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict

import numpy as np


@dataclass
class HoleMeasurement:
    """Measurement result for a single hole."""

    hole_id: str
    hole_name: str
    nominal_mm: float
    measured_mm: float
    delta_mm: float  # measured − nominal
    center_x_px: float
    center_y_px: float
    diameter_px: float
    status: str  # "PASS" or "FAIL"
    binarization_method: str = "Otsu"
    subpixel_method: str = "Sobel_Parabola"


@dataclass
class MeasurementRun:
    """One inspection run containing multiple hole measurements."""

    run_id: str
    timestamp: str
    plate_id: str
    plate_name: str
    model: str  # "RAW", "Bicubic", "EDSR", …
    resolution: str  # "3840x2160", "2560x1440", …
    height_profile: str  # e.g. "25cm"
    calibration_profile_id: str
    tolerance_mm: float
    binarization_method: str = "Otsu"
    subpixel_method: str = "Sobel_Parabola"
    holes: List[HoleMeasurement] = field(default_factory=list)
    camera_settings: Dict = field(default_factory=dict)

    # Aggregate stats (computed after measurement)
    bias_mm: float = 0.0
    mae_mm: float = 0.0
    sd_mm: float = 0.0
    max_ae_mm: float = 0.0


# Column order used by both the master CSV and filtered exports.
_CSV_COLUMNS: List[str] = [
    "run_id",
    "timestamp",
    "plate_id",
    "plate_name",
    "hole_id",
    "hole_name",
    "nominal_mm",
    "measured_mm",
    "delta_mm",
    "model",
    "binarization_method",
    "subpixel_method",
    "resolution",
    "height_profile",
    "calibration_profile_id",
    "tolerance_mm",
    "status",
    "bias_mm",
    "mae_mm",
    "sd_mm",
    "max_ae_mm",
]


class Storage:
    """Persist and query measurement runs."""

    def __init__(self, data_dir: Path) -> None:
        """Initialise storage directories and CSV.

        Args:
            data_dir: Root data directory, e.g. ``skripsi/data``.
        """
        self.results_dir: Path = data_dir / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path: Path = self.results_dir / "all_measurements.csv"
        self._ensure_csv_header()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_csv_header(self) -> None:
        """Create the master CSV with a header row if it does not exist."""
        if self.csv_path.exists():
            return
        with open(
            self.csv_path, "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.writer(fh)
            writer.writerow(_CSV_COLUMNS)

    @staticmethod
    def _compute_stats(run: MeasurementRun) -> None:
        """Compute aggregate statistics and set them on *run*.

        * ``bias_mm``  — mean of delta values.
        * ``mae_mm``   — mean of absolute delta values.
        * ``sd_mm``    — standard deviation of delta values.
        * ``max_ae_mm`` — maximum absolute delta value.

        If *run* has no holes all stats are left at ``0.0``.
        """
        if not run.holes:
            run.bias_mm = 0.0
            run.mae_mm = 0.0
            run.sd_mm = 0.0
            run.max_ae_mm = 0.0
            return

        deltas = np.array([h.delta_mm for h in run.holes], dtype=np.float64)
        abs_deltas = np.abs(deltas)

        run.bias_mm = float(np.mean(deltas))
        run.mae_mm = float(np.mean(abs_deltas))
        # Sample standard deviation (ddof=1), matching the manuscript's
        # metric definition in Bab 2.1.5. A single hole has no spread.
        run.sd_mm = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
        run.max_ae_mm = float(np.max(abs_deltas))

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save_run(self, run: MeasurementRun) -> Path:
        """Persist a measurement run (JSON + CSV).

        Aggregate statistics are computed before writing.

        Args:
            run: The run to save.

        Returns:
            Absolute path to the JSON file.
        """
        self._compute_stats(run)

        # --- JSON -------------------------------------------------------
        json_path = self.results_dir / f"{run.run_id}.json"
        data = asdict(run)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

        # --- CSV (append one row per hole) ------------------------------
        with open(
            self.csv_path, "a", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.writer(fh)
            for hole in run.holes:
                row = [
                    run.run_id,
                    run.timestamp,
                    run.plate_id,
                    run.plate_name,
                    hole.hole_id,
                    hole.hole_name,
                    hole.nominal_mm,
                    hole.measured_mm,
                    hole.delta_mm,
                    run.model,
                    getattr(run, "binarization_method", "Otsu"),
                    getattr(run, "subpixel_method", "Sobel_Parabola"),
                    run.resolution,
                    run.height_profile,
                    run.calibration_profile_id,
                    run.tolerance_mm,
                    hole.status,
                    run.bias_mm,
                    run.mae_mm,
                    run.sd_mm,
                    run.max_ae_mm,
                ]
                writer.writerow(row)

        return json_path

    def load_run(self, run_id: str) -> Optional[MeasurementRun]:
        """Load a single run from its JSON file.

        Args:
            run_id: The run identifier.

        Returns:
            A :class:`MeasurementRun` or ``None`` if not found.
        """
        json_path = self.results_dir / f"{run_id}.json"
        if not json_path.exists():
            return None
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                data: dict = json.load(fh)
            holes_data = data.pop("holes", [])
            data.pop("binarization_method", None)
            data.pop("subpixel_method", None)
            bin_m = data.get("binarization_method", "Otsu")
            sub_m = data.get("subpixel_method", "Sobel_Parabola")
            holes = []
            for h in holes_data:
                h_copy = dict(h)
                holes.append(HoleMeasurement(
                    hole_id=h_copy.get("hole_id", ""),
                    hole_name=h_copy.get("hole_name", ""),
                    nominal_mm=float(h_copy.get("nominal_mm", 0.0)),
                    measured_mm=float(h_copy.get("measured_mm", 0.0)),
                    delta_mm=float(h_copy.get("delta_mm", 0.0)),
                    center_x_px=float(h_copy.get("center_x_px", 0.0)),
                    center_y_px=float(h_copy.get("center_y_px", 0.0)),
                    diameter_px=float(h_copy.get("diameter_px", 0.0)),
                    status=h_copy.get("status", "FAIL"),
                    binarization_method=h_copy.get("binarization_method", bin_m),
                    subpixel_method=h_copy.get("subpixel_method", sub_m),
                ))
            return MeasurementRun(
                run_id=data.get("run_id", ""),
                timestamp=data.get("timestamp", ""),
                plate_id=data.get("plate_id", ""),
                plate_name=data.get("plate_name", ""),
                model=data.get("model", "RAW"),
                resolution=data.get("resolution", ""),
                height_profile=data.get("height_profile", ""),
                calibration_profile_id=data.get("calibration_profile_id", ""),
                tolerance_mm=float(data.get("tolerance_mm", 0.05)),
                binarization_method=bin_m,
                subpixel_method=sub_m,
                holes=holes,
                camera_settings=data.get("camera_settings", {}),
                bias_mm=float(data.get("bias_mm", 0.0)),
                mae_mm=float(data.get("mae_mm", 0.0)),
                sd_mm=float(data.get("sd_mm", 0.0)),
                max_ae_mm=float(data.get("max_ae_mm", 0.0)),
            )
        except Exception:
            return None

    def load_all_runs(self) -> List[MeasurementRun]:
        """Load every run from JSON files, sorted by ``timestamp`` descending."""
        runs: List[MeasurementRun] = []
        for json_path in self.results_dir.glob("*.json"):
            run = self.load_run(json_path.stem)
            if run is not None:
                runs.append(run)
        runs.sort(key=lambda r: r.timestamp, reverse=True)
        return runs

    # ------------------------------------------------------------------
    # Filtering / export
    # ------------------------------------------------------------------

    def filter_runs(
        self,
        plate_id: Optional[str] = None,
        model: Optional[str] = None,
        resolution: Optional[str] = None,
        height_profile: Optional[str] = None,
    ) -> List[MeasurementRun]:
        """Load all runs then keep only those matching the given criteria.

        A ``None`` value means *no filter* on that field.

        Returns:
            Filtered list of :class:`MeasurementRun`, sorted by timestamp
            descending.
        """
        runs = self.load_all_runs()
        filtered: List[MeasurementRun] = []
        for r in runs:
            if plate_id is not None and r.plate_id != plate_id:
                continue
            if model is not None and r.model != model:
                continue
            if resolution is not None and r.resolution != resolution:
                continue
            if height_profile is not None and r.height_profile != height_profile:
                continue
            filtered.append(r)
        return filtered

    def export_filtered_csv(
        self,
        runs: List[MeasurementRun],
        output_path: Path,
    ) -> None:
        """Export the given runs to a CSV file with one row per hole.

        Args:
            runs: Runs to export.
            output_path: Destination CSV path.
        """
        export_columns = [
            "run_id",
            "timestamp",
            "plate_id",
            "plate_name",
            "hole_id",
            "hole_name",
            "nominal_mm",
            "measured_mm",
            "delta_mm",
            "model",
            "resolution",
            "height_profile",
            "calibration_profile_id",
            "tolerance_mm",
            "status",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(export_columns)
            for run in runs:
                for hole in run.holes:
                    row = [
                        run.run_id,
                        run.timestamp,
                        run.plate_id,
                        run.plate_name,
                        hole.hole_id,
                        hole.hole_name,
                        hole.nominal_mm,
                        hole.measured_mm,
                        hole.delta_mm,
                        run.model,
                        getattr(run, "binarization_method", "Otsu"),
                        getattr(run, "subpixel_method", "Sobel_Parabola"),
                        run.resolution,
                        run.height_profile,
                        run.calibration_profile_id,
                        run.tolerance_mm,
                        hole.status,
                    ]
                    writer.writerow(row)

    def get_unique_values(self, field_name: str) -> List[str]:
        """Return sorted unique values for *field_name* across all runs.

        Supported field names: ``model``, ``resolution``, ``plate_id``,
        ``height_profile``.

        Args:
            field_name: Attribute name on :class:`MeasurementRun`.

        Returns:
            Sorted list of unique string values.

        Raises:
            ValueError: If *field_name* is not a valid run attribute.
        """
        allowed = {"model", "resolution", "plate_id", "height_profile"}
        if field_name not in allowed:
            raise ValueError(
                f"field_name must be one of {allowed}, got '{field_name}'"
            )
        runs = self.load_all_runs()
        values = {getattr(r, field_name) for r in runs}
        return sorted(values)
