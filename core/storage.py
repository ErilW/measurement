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
        run.sd_mm = float(np.std(deltas, ddof=0))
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
            data["holes"] = [
                HoleMeasurement(**h) for h in data.get("holes", [])
            ]
            return MeasurementRun(**data)
        except (json.JSONDecodeError, TypeError, KeyError):
            return None

    def load_all_runs(self) -> List[MeasurementRun]:
        """Load every run from JSON files, sorted by ``timestamp`` descending."""
        runs: List[MeasurementRun] = []
        for json_path in self.results_dir.glob("*.json"):
            try:
                with open(json_path, "r", encoding="utf-8") as fh:
                    data: dict = json.load(fh)
                data["holes"] = [
                    HoleMeasurement(**h) for h in data.get("holes", [])
                ]
                runs.append(MeasurementRun(**data))
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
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
