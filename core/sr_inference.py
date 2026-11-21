"""Super-resolution model management and inference.

Built-in modes: RAW and Bicubic.  The five official experiment models
(EDSR, SwinIR, RCAN, HAT, Real-ESRGAN) run through the Kaggle-identical
engine in :mod:`core.sr_engine`: official repositories at locked
commits, official weights, strict load, executed as a subprocess.
Official-model failures raise — they are NEVER silently replaced by
bicubic output.  Uploaded custom PyTorch models remain supported via
the legacy registry path.
"""

import json
import os
import shutil
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict

import cv2
import numpy as np


BUILTIN: List[str] = ["RAW", "Bicubic"]
OFFICIAL_MODELS: List[str] = ["EDSR", "SwinIR", "RCAN", "HAT", "Real-ESRGAN"]
SR_FAMILIES: List[str] = list(OFFICIAL_MODELS)


@dataclass
class SRModelInfo:
    """Metadata for a registered SR model."""

    name: str  # e.g. "EDSR"
    family: str  # one of SR_FAMILIES
    pt_path: str  # absolute path to .pt file
    scale: int = 4
    loaded: bool = False  # True if weights file exists on disk


class SRInference:
    """Register, cache, and run super-resolution models."""

    def __init__(self, models_dir: Path) -> None:
        """Initialise the inference engine.

        Args:
            models_dir: Directory for model weights, e.g. ``core/models/``.
        """
        self.models_dir: Path = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        # Engine cache (official repos + weights) for the five official
        # models; override with env SR_ENGINE_WORK if needed.
        self.engine_work_dir: Path = Path(
            os.environ.get(
                "SR_ENGINE_WORK", str(self.models_dir / "sr_engine_work")
            )
        )
        self.log = None  # optional callable(str) for engine log lines
        self.registry_path: Path = self.models_dir / "registry.json"
        self.registry: Dict[str, SRModelInfo] = {}
        self._torch_models: dict = {}  # cached loaded PyTorch model objects
        self._load_registry()

    # ------------------------------------------------------------------
    # Registry persistence
    # ------------------------------------------------------------------

    def _load_registry(self) -> None:
        """Load ``registry.json`` and verify file existence for each entry."""
        if not self.registry_path.exists():
            self.registry = {}
            return

        try:
            with open(self.registry_path, "r", encoding="utf-8") as fh:
                data: dict = json.load(fh)
        except (json.JSONDecodeError, OSError):
            self.registry = {}
            return

        self.registry = {}
        for name, entry in data.items():
            info = SRModelInfo(**entry)
            info.loaded = Path(info.pt_path).exists()
            self.registry[name] = info

    def _save_registry(self) -> None:
        """Persist the current registry to ``registry.json``."""
        data: Dict[str, dict] = {
            name: asdict(info) for name, info in self.registry.items()
        }
        with open(self.registry_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    def upload_model(
        self,
        name: str,
        family: str,
        source_path: str,
    ) -> SRModelInfo:
        """Copy a ``.pt`` file into *models_dir* and register it.

        Args:
            name: Human-readable model name.
            family: Must be one of :data:`SR_FAMILIES`.
            source_path: Absolute path to the source ``.pt`` file.

        Returns:
            The newly created :class:`SRModelInfo`.

        Raises:
            ValueError: If *family* is not in :data:`SR_FAMILIES` or the
                source file does not exist.
        """
        if family not in SR_FAMILIES:
            raise ValueError(
                f"family must be one of {SR_FAMILIES}, got '{family}'"
            )
        src = Path(source_path)
        if not src.exists():
            raise ValueError(f"Source file does not exist: {source_path}")

        dest_name = f"{family}_{name}.pt"
        dest_path = self.models_dir / dest_name
        shutil.copy2(str(src), str(dest_path))

        info = SRModelInfo(
            name=name,
            family=family,
            pt_path=str(dest_path),
            scale=4,
            loaded=True,
        )
        self.registry[name] = info
        self._save_registry()
        return info

    def remove_model(self, name: str) -> bool:
        """Remove a model from the registry and delete its ``.pt`` file.

        Args:
            name: Registered model name.

        Returns:
            ``True`` if the model was found and removed, ``False`` otherwise.
        """
        info = self.registry.pop(name, None)
        if info is None:
            return False

        pt = Path(info.pt_path)
        if pt.exists():
            pt.unlink()

        # Evict from torch cache
        self._torch_models.pop(name, None)
        self._save_registry()
        return True

    def list_models(self) -> List[SRModelInfo]:
        """Return all models including the two built-in pseudo-entries.

        ``RAW`` and ``Bicubic`` always appear first, marked as *loaded*.
        """
        builtins = [
            SRModelInfo(name="RAW", family="builtin", pt_path="", scale=4, loaded=True),
            SRModelInfo(name="Bicubic", family="builtin", pt_path="", scale=4, loaded=True),
        ]
        officials = [
            SRModelInfo(name=m, family=m, pt_path="", scale=4, loaded=True)
            for m in OFFICIAL_MODELS
        ]
        registered = sorted(
            (m for m in self.registry.values() if m.name not in OFFICIAL_MODELS),
            key=lambda m: m.name,
        )
        return builtins + officials + list(registered)

    def get_all_model_names(self) -> List[str]:
        """RAW, Bicubic, the five official engine models, then uploads."""
        extras = sorted(
            n for n in self.registry.keys() if n not in OFFICIAL_MODELS
        )
        return BUILTIN + list(OFFICIAL_MODELS) + extras

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def apply_sr(self, image: np.ndarray, model_name: str) -> np.ndarray:
        """Apply super-resolution to a BGR image.

        Args:
            image: Input BGR ``np.ndarray`` (``uint8``).
            model_name: One of the names returned by :meth:`get_all_model_names`.

        Returns:
            BGR ``np.ndarray``.  Original size for ``RAW``, ×4 for everything
            else.
        """
        if model_name == "RAW":
            return image

        if model_name == "Bicubic":
            return self._bicubic_upscale(image)

        if model_name in OFFICIAL_MODELS:
            # Official experiment model: Kaggle-identical engine.
            # Failure raises RuntimeError — no bicubic substitution,
            # because a silent fallback would corrupt measurements.
            out = self.apply_sr_batch({"image.png": image}, model_name)
            return out["image.png"]

        # Uploaded custom model (legacy registry path)
        info = self.registry.get(model_name)
        if info is None or not info.loaded:
            print(
                f"[SRInference] Model '{model_name}' not found or weights "
                f"missing — falling back to Bicubic."
            )
            return self._bicubic_upscale(image)

        try:
            self._load_torch_model(info)
            model = self._torch_models.get(model_name)
            if model is None:
                raise RuntimeError("Model failed to load")
            return self._run_torch_inference(model, image)
        except Exception as exc:
            print(
                f"[SRInference] Inference failed for '{model_name}': {exc} "
                f"— falling back to Bicubic."
            )
            return self._bicubic_upscale(image)

    def apply_sr_batch(
        self, images: Dict[str, np.ndarray], model_name: str
    ) -> Dict[str, np.ndarray]:
        """Apply one model to many BGR images at once.

        For official models this runs the engine a single time for the
        whole batch (weights load once).  Keys are file names used only
        for staging; the returned dict carries the same keys.
        """
        if model_name == "RAW":
            return dict(images)
        if model_name == "Bicubic":
            return {k: self._bicubic_upscale(v) for k, v in images.items()}
        if model_name in OFFICIAL_MODELS:
            from core.sr_engine.runner import run_engine_batch

            return run_engine_batch(
                model_name, images, self.engine_work_dir, log=self.log
            )
        return {k: self.apply_sr(v, model_name) for k, v in images.items()}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bicubic_upscale(image: np.ndarray) -> np.ndarray:
        """Upscale *image* ×4 using bicubic interpolation."""
        h, w = image.shape[:2]
        return cv2.resize(
            image,
            (w * 4, h * 4),
            interpolation=cv2.INTER_CUBIC,
        )

    def _load_torch_model(self, info: SRModelInfo) -> None:
        """Load a PyTorch model from its ``.pt`` file and cache it.

        If ``torch`` is not installed the method prints a warning and
        returns without raising.
        """
        if info.name in self._torch_models:
            return  # already cached

        try:
            import torch  # type: ignore[import-untyped]
        except ImportError:
            print(
                "[SRInference] PyTorch is not installed — cannot load "
                f"model '{info.name}'."
            )
            return

        try:
            model = torch.load(
                info.pt_path,
                map_location="cpu",
                weights_only=False,
            )
            if hasattr(model, "eval"):
                model.eval()
            self._torch_models[info.name] = model
        except Exception as exc:
            print(f"[SRInference] Failed to load '{info.name}': {exc}")

    def _run_torch_inference(
        self, model: object, image: np.ndarray
    ) -> np.ndarray:
        """Run forward pass through a PyTorch model.

        Pipeline: BGR → RGB, HWC → CHW, normalise to [0, 1],
        inference under ``torch.no_grad()``, CHW → HWC, denormalise,
        RGB → BGR, clip to [0, 255], cast to ``uint8``.

        Falls back to bicubic on any error.
        """
        try:
            import torch  # type: ignore[import-untyped]

            # Pre-process
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = (
                torch.from_numpy(img_rgb.transpose(2, 0, 1))
                .float()
                .div(255.0)
                .unsqueeze(0)
            )

            with torch.no_grad():
                output = model(tensor)

            # Post-process
            out_np: np.ndarray = (
                output.squeeze(0).clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
            )
            out_hwc = out_np.transpose(1, 2, 0)  # CHW → HWC
            out_bgr = cv2.cvtColor(out_hwc, cv2.COLOR_RGB2BGR)
            return out_bgr

        except Exception as exc:
            print(
                f"[SRInference] Torch inference error: {exc} "
                f"— falling back to Bicubic."
            )
            return self._bicubic_upscale(image)

    def prepare_model(self, model_name: str) -> bool:
        """Make sure a model's weights are downloaded and cached.

        Official engine models download their official repo + weights
        on first use; this triggers that download up front (e.g. when
        the user selects the model) instead of mid-inspection.
        RAW/Bicubic need nothing. Raises RuntimeError on failure.
        """
        if model_name in ("RAW", "Bicubic"):
            return True
        if model_name in OFFICIAL_MODELS:
            from core.sr_engine.runner import prepare_model as _prep

            return _prep(model_name, self.engine_work_dir, log=self.log)
        info = self.registry.get(model_name)
        if info is None or not info.loaded:
            raise RuntimeError(
                f"Model '{model_name}' belum diunggah (file .pt tidak ada)."
            )
        return True
