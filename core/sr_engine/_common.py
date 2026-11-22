#!/usr/bin/env python
"""Batch x4 super-resolution over the 176 full-grid hole crops.

Common driver written for the full-grid mission. The model-specific
``setup(ctx)`` function (appended below this driver) must return a dict:
    {
      "model": <torch.nn.Module already loaded and in eval mode>,
      "report": <dict describing the verified weight load>,
      "range": 1.0 or 255.0   # input/output value range of the model,
      "forward": optional callable replacing model(tensor),
    }
Every crop PNG attached through the input dataset is upscaled and written
to the output folder under the identical file name. Per-image failures are
recorded in status.json instead of aborting the batch.
"""

import glob
import importlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch
from PIL import Image

# [LOCAL-ADAPTER] satu-satunya penyesuaian lingkungan: folder kerja lokal
# (di Kaggle baris ini: WORKDIR = "/kaggle/working")
WORKDIR = os.environ.get("SR_WORK_DIR", os.path.join(os.getcwd(), "sr_work"))
OUTDIR = os.path.join(WORKDIR, "output")
os.makedirs(OUTDIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def note(msg):
    print(msg, flush=True)


def shell(cmd, cwd=None):
    note("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd)


def list_crops():
    # [LOCAL-ADAPTER] sumber lokal: semua PNG di SR_INPUT_DIR (di Kaggle:
    # glob "/kaggle/input/**/*.png" dengan saringan nama "_L"; di sini folder
    # input hanya berisi file yang dipilih pengguna, jadi saringan tidak perlu)
    root = os.environ["SR_INPUT_DIR"]
    return sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))


def _download_once(url, dest):
    """Stream a URL to dest with urllib only.

    The previous implementation shelled out to wget, which does not
    exist on Windows (the PATH shim is a .bat that CreateProcess
    cannot launch), so every official-weights download failed there
    with WinError 2 before any network traffic happened.
    """
    import urllib.request
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (SR engine downloader)"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        note(f"HTTP {resp.status} dari {url} "
             f"(Content-Length: {resp.headers.get('Content-Length')})")
        written = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            written += len(chunk)
        note(f"unduhan selesai: {written} byte tertulis ke {dest}")


def download(url, dest, min_bytes=1_000_000, tries=4):
    """Download a file with retries and a size sanity check.

    An existing file that already passes the size check is reused:
    when the weights are already in the work dir the engine must run
    straight away, not re-download tens of MB on every run.
    """
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        note(f"sudah ada, unduhan dilewati: {dest} "
             f"({os.path.getsize(dest)} byte)")
        return dest
    for attempt in range(1, tries + 1):
        try:
            note(f"+ download {url} -> {dest}")
            _download_once(url, dest)
            size = os.path.getsize(dest)
            if size >= min_bytes:
                note(f"download OK: {dest} ({size} byte)")
                return dest
            note(f"download attempt {attempt}: file too small "
                 f"({size} byte < {min_bytes}), retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"download attempt {attempt} failed: {exc!r}")
        time.sleep(5)
    raise RuntimeError(f"could not download {url}")


def download_gdrive(file_id, dest, min_bytes=1_000_000):
    """Download a public Google Drive file by id (via gdown)."""
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        note(f"sudah ada, unduhan dilewati: {dest} "
             f"({os.path.getsize(dest)} byte)")
        return dest
    try:
        import gdown  # noqa: F401
    except ImportError:
        shell([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown
    for attempt in range(1, 4):
        try:
            gdown.download(id=file_id, output=dest, quiet=True)
            if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
                return dest
            note(f"gdrive attempt {attempt}: file too small, retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"gdrive attempt {attempt} failed: {exc}")
        time.sleep(5)
    raise RuntimeError(f"could not download gdrive id {file_id}")


def get_repo(url, commit, dirname):
    """Clone an official repository and check out the pinned commit."""
    dest = os.path.join(WORKDIR, dirname)
    if not os.path.isdir(dest):
        shell(["git", "clone", "-q", url, dest])
    shell(["git", "-C", dest, "checkout", "-q", commit])
    return dest


def stub_package(name, path=None):
    """Register a package module without executing its real __init__."""
    mod = types.ModuleType(name)
    mod.__path__ = [path] if path else []
    sys.modules[name] = mod
    return mod


def stub_registry():
    """Minimal stand-in for basicsr's ARCH_REGISTRY decorator registry."""

    class _Registry:
        def __init__(self, name):
            self.name = name
            self._obj_map = {}

        def register(self, obj=None, name=None):
            def _wrap(cls):
                self._obj_map[name or cls.__name__] = cls
                return cls

            return _wrap(obj) if obj is not None else _wrap

        def get(self, name):
            return self._obj_map[name]

    mod = types.ModuleType("basicsr.utils.registry")
    mod.ARCH_REGISTRY = _Registry("arch")
    mod.MODEL_REGISTRY = _Registry("model")
    mod.DATASET_REGISTRY = _Registry("dataset")
    mod.LOSS_REGISTRY = _Registry("loss")
    mod.METRIC_REGISTRY = _Registry("metric")
    sys.modules["basicsr.utils.registry"] = mod
    return mod


def stub_basicsr_utils():
    """Stub 'basicsr.utils' exposing only what arch files ask of it."""
    mod = types.ModuleType("basicsr.utils")
    mod.get_root_logger = lambda *a, **k: logging.getLogger("basicsr")
    sys.modules["basicsr.utils"] = mod
    return mod


def stub_dcn():
    """Stub 'basicsr.ops.dcn' (deformable conv is unused by SR generators)."""
    pkg = types.ModuleType("basicsr.ops")
    pkg.__path__ = []
    sys.modules["basicsr.ops"] = pkg
    mod = types.ModuleType("basicsr.ops.dcn")

    class _Dummy(torch.nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

        def forward(self, x, *a, **k):
            return x

    mod.ModulatedDeformConvPack = _Dummy
    mod.DeformConvPack = _Dummy
    mod.modulated_deform_conv = lambda *a, **k: None
    mod.deform_conv = lambda *a, **k: None
    sys.modules["basicsr.ops.dcn"] = mod
    return mod


def load_module_from_file(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def strict_report(model, checkpoint):
    """Compare a checkpoint against a model and load it strictly.

    Returns a report dict. Raises if keys or shapes do not match exactly.
    """
    if isinstance(checkpoint, dict):
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    own = model.state_dict()
    missing = sorted(k for k in own if k not in checkpoint)
    unexpected = sorted(k for k in checkpoint if k not in own)
    shape_bad = sorted(
        k
        for k in own
        if k in checkpoint and tuple(own[k].shape) != tuple(checkpoint[k].shape)
    )
    report = {
        "checkpoint_tensors": len(checkpoint),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_bad,
    }
    note("strict-load report: " + json.dumps(report))
    if missing or unexpected or shape_bad:
        raise RuntimeError("state dict does not strictly match the model")
    torch.nn.Module.load_state_dict(model, checkpoint, strict=True)
    return report


def load_report(model, checkpoint, param_key=None):
    """Load with an explicit param key, reporting the key/shape diff."""
    if param_key is not None:
        checkpoint = checkpoint[param_key]
    own = model.state_dict()
    missing = sorted(k for k in own if k not in checkpoint)
    unexpected = sorted(k for k in checkpoint if k not in own)
    shape_bad = sorted(
        k
        for k in own
        if k in checkpoint and tuple(own[k].shape) != tuple(checkpoint[k].shape)
    )
    report = {
        "param_key": param_key,
        "checkpoint_tensors": len(checkpoint),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_bad,
    }
    note("load report: " + json.dumps(report))
    return report, checkpoint


class Ctx:
    workdir = WORKDIR
    device = DEVICE
    note = staticmethod(note)
    shell = staticmethod(shell)
    download = staticmethod(download)
    download_gdrive = staticmethod(download_gdrive)
    get_repo = staticmethod(get_repo)
    stub_package = staticmethod(stub_package)
    stub_registry = staticmethod(stub_registry)
    stub_basicsr_utils = staticmethod(stub_basicsr_utils)
    stub_dcn = staticmethod(stub_dcn)
    load_module_from_file = staticmethod(load_module_from_file)
    strict_report = staticmethod(strict_report)
    load_report = staticmethod(load_report)


def run_batch(setup_result):
    model = setup_result.get("model")
    if isinstance(model, torch.nn.Module):
        model = model.to(DEVICE).eval()
    value_range = float(setup_result.get("range", 1.0))
    forward = setup_result.get("forward")
    crops = list_crops()
    note(f"device={DEVICE} crops_found={len(crops)}")
    if len(crops) != 176:
        note(f"WARNING: expected 176 crops, found {len(crops)}")
    done, failed = [], []
    started = time.time()
    for path in crops:
        name = os.path.basename(path)
        try:
            img = Image.open(path).convert("RGB")
            arr = np.asarray(img).astype(np.float32) / 255.0 * value_range
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out = forward(tensor) if forward is not None else model(tensor)
            out = out.float().clamp(0, value_range) / value_range
            out = (out * 255.0).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
            Image.fromarray(out).save(os.path.join(OUTDIR, name))
            done.append(name)
            note(f"ok {name} {img.size} -> {Image.fromarray(out).size}")
        except Exception as exc:  # noqa: BLE001
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            failed.append({"file": name, "error": repr(exc)})
            note(f"FAIL {name}: {exc!r}")
    status = {
        "model": setup_result.get("name", "unknown"),
        "repo": setup_result.get("repo"),
        "commit": setup_result.get("commit"),
        "load": setup_result.get("report"),
        "extra": setup_result.get("extra"),
        "n_ok": len(done),
        "n_failed": len(failed),
        "failed": failed,
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUTDIR, "status.json"), "w") as fh:
        json.dump(status, fh, indent=1)
    note("SUMMARY " + json.dumps({k: status[k] for k in ("n_ok", "n_failed", "seconds")}))


def main():
    result = setup(Ctx)
    run_batch(result)


if __name__ == "__main__":
    main()
