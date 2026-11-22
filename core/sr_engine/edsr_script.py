#!/usr/bin/env python
"""EDSR x4 inference over the 176 full-grid hole crops.

Self-contained Kaggle script written for the full-grid mission:
  1. clone the official EDSR-PyTorch repository at the release-era commit,
  2. download the official x4 weights from the authors' server,
  3. build the full-size EDSR (32 blocks, 256 feats, res_scale 0.1),
  4. verify a strict state-dict load (key sets and shapes compared manually,
     then loaded through nn.Module.load_state_dict with strict=True),
  5. upscale every crop PNG attached through the input dataset by 4x and
     write the results, under identical file names, to the output folder.

Per-image failures are caught, recorded in status.json, and do not abort
the batch.
"""

import glob
import json
import os
import subprocess
import sys
import tarfile
import time
import types

import numpy as np
import torch
from PIL import Image

REPO_URL = "https://github.com/sanghyun-son/EDSR-PyTorch"
REPO_COMMIT = "f5f492b077dc69cc5a15c16f0d43bb8bbf4c1eaf"
WEIGHTS_TAR_URL = "https://cv.snu.ac.kr/research/EDSR/model_pytorch.tar"
WEIGHTS_DIRECT_URL = "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt"

# [LOCAL-ADAPTER] satu-satunya penyesuaian lingkungan: folder kerja lokal
# (di Kaggle baris ini: WORKDIR = "/kaggle/working")
WORKDIR = os.environ.get("SR_WORK_DIR", os.path.join(os.getcwd(), "sr_work"))
OUTDIR = os.path.join(WORKDIR, "output")
REPO_DIR = os.path.join(WORKDIR, "edsr_repo")
os.makedirs(OUTDIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def note(msg):
    print(msg, flush=True)


def shell(cmd):
    note("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def list_crops():
    # [LOCAL-ADAPTER] sumber lokal: semua PNG di SR_INPUT_DIR (di Kaggle:
    # glob "/kaggle/input/**/*.png" dengan saringan nama "_L"; di sini folder
    # input hanya berisi file yang dipilih pengguna, jadi saringan tidak perlu)
    root = os.environ["SR_INPUT_DIR"]
    return sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))


def _download_once(url, dest):
    """Stream a URL to dest with urllib only (no wget: it does not
    exist on Windows, which made every attempt fail with WinError 2
    before any network traffic happened)."""
    import urllib.request
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (SR engine downloader)"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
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


def fetch_weights():
    """Return the local path of EDSR_x4.pt, downloading it if needed."""
    target = os.path.join(WORKDIR, "EDSR_x4.pt")
    if os.path.exists(target) and os.path.getsize(target) > 100_000_000:
        return target
    tar_path = os.path.join(WORKDIR, "model_pytorch.tar")
    for attempt in range(1, 5):
        try:
            note(f"+ download {WEIGHTS_TAR_URL} -> {tar_path}")
            _download_once(WEIGHTS_TAR_URL, tar_path)
            tar_size = os.path.getsize(tar_path)
            if tar_size > 400_000_000:
                with tarfile.open(tar_path) as tar:
                    for member in tar.getmembers():
                        if os.path.basename(member.name) == "EDSR_x4.pt":
                            member.name = os.path.basename(member.name)
                            tar.extract(member, WORKDIR)
                            break
                if os.path.exists(target):
                    return target
            note(f"tar attempt {attempt}: unexpected content "
                 f"({tar_size} byte, expected > 400000000), retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"tar attempt {attempt} failed: {exc}")
        time.sleep(5)
    note("falling back to the direct official weights file")
    for attempt in range(1, 5):
        try:
            note(f"+ download {WEIGHTS_DIRECT_URL} -> {target}")
            _download_once(WEIGHTS_DIRECT_URL, target)
            direct_size = os.path.getsize(target)
            if direct_size > 100_000_000:
                return target
            note(f"direct attempt {attempt}: file too small "
                 f"({direct_size} byte, expected > 100000000), retrying")
        except Exception as exc:  # noqa: BLE001
            note(f"direct attempt {attempt} failed: {exc}")
        time.sleep(5)
    raise RuntimeError("could not obtain official EDSR x4 weights")


def build_model():
    """Instantiate the official EDSR class from the cloned repo."""
    if not os.path.isdir(REPO_DIR):
        shell(["git", "clone", "-q", REPO_URL, REPO_DIR])
    shell(["git", "-C", REPO_DIR, "checkout", "-q", REPO_COMMIT])
    pkg = types.ModuleType("model")
    pkg.__path__ = [os.path.join(REPO_DIR, "code", "model")]
    sys.modules["model"] = pkg
    import importlib

    importlib.import_module("model.common")
    edsr_module = importlib.import_module("model.EDSR")
    args = types.SimpleNamespace(
        n_resblocks=32,
        n_feats=256,
        res_scale=0.1,
        scale=[4],
        rgb_range=255,
        n_colors=3,
    )
    return edsr_module.EDSR(args)


def verified_load(model, weights_path):
    checkpoint = torch.load(weights_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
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


def upscale_one(model, src_path, dst_path):
    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)
    out = out.clamp(0, 255).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(out).save(dst_path)
    return Image.open(src_path).size, Image.fromarray(out).size


def main():
    started = time.time()
    crops = list_crops()
    note(f"device={DEVICE} crops_found={len(crops)}")
    if len(crops) != 176:
        note(f"WARNING: expected 176 crops, found {len(crops)}")
    weights = fetch_weights()
    note(f"weights: {weights} ({os.path.getsize(weights)} bytes)")
    model = build_model().to(DEVICE).eval()
    report = verified_load(model, weights)

    done, failed = [], []
    for path in crops:
        name = os.path.basename(path)
        try:
            in_size, out_size = upscale_one(model, path, os.path.join(OUTDIR, name))
            done.append({"file": name, "in": in_size, "out": out_size})
            note(f"ok {name} {in_size} -> {out_size}")
        except Exception as exc:  # noqa: BLE001
            failed.append({"file": name, "error": repr(exc)})
            note(f"FAIL {name}: {exc!r}")
    status = {
        "model": "EDSR",
        "repo": REPO_URL,
        "commit": REPO_COMMIT,
        "strict_load": report,
        "n_ok": len(done),
        "n_failed": len(failed),
        "failed": failed,
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(OUTDIR, "status.json"), "w") as fh:
        json.dump(status, fh, indent=1)
    note("SUMMARY " + json.dumps({k: status[k] for k in ("n_ok", "n_failed", "seconds")}))


if __name__ == "__main__":
    main()
