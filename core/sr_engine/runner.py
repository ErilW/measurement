"""Jembatan app -> engine SR Kaggle (core/sr_engine).

Menjalankan inference model resmi (EDSR, SwinIR, RCAN, HAT, Real-ESRGAN)
persis seperti kernel Kaggle misi: script engine dirangkai oleh build.py
dari _common.py + potongan model yang byte-identik dengan misi, lalu
dijalankan sebagai subprocess Python terpisah. Repo resmi dan bobot
resmi diunduh sekali ke work_dir lalu dipakai ulang dari cache.

Gambar dipertukarkan lewat file PNG di folder staging di dalam
work_dir (tulis cv2.imwrite, baca cv2.imread) supaya jalur pikselnya
sama dengan jalur file di Kaggle.

Kegagalan TIDAK pernah diganti hasil lain: fungsi ini melempar
RuntimeError berisi potongan log engine.
"""
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from . import build as _build

MODELS = [
    "EDSR", "SwinIR", "SwinIR-DIV2K", "RCAN", "HAT", "Real-ESRGAN",
    "SAFMN", "SRFormer", "SPSR", "BSRGAN", "ESRGAN",
]
_ENGINE_DIR = Path(__file__).resolve().parent

# Satu-satunya pengaman konkurensi engine. Semua pemakaian engine
# (prepare di thread latar, inspeksi di thread utama, grid di thread
# grid) berbagi satu work_dir yang sama (staging_in + output yang
# sama), jadi dua run_engine_batch yang tumpang tindih saling
# menghapus staging dan saling menimpa output. Tanpa lock ini,
# prepare selalu gagal dengan "tidak menghasilkan keluaran untuk
# '_prepare.png'" karena engine-nya malah memproses crop batch, dan
# dua `git checkout` yang bersamaan tabrakan di index.lock. Lock ini
# membuat run_engine_batch berjalan satu per satu; pemanggil yang
# datang belakangan menunggu, bukan gagal.
_ENGINE_LOCK = threading.RLock()


def _remove_stale_git_locks(work_dir):
    """Hapus index.lock sisa dari run yang mati (mis. tabrakan git
    checkout saat dua engine jalan bersamaan). Aman dihapus karena
    pemanggil sudah memegang _ENGINE_LOCK, jadi tidak ada engine lain
    yang sedang git checkout."""
    for lock in Path(work_dir).glob("*/.git/index.lock"):
        try:
            lock.unlink()
        except OSError:
            pass


def _python_exe() -> str:
    return os.environ.get("SR_ENGINE_PYTHON") or sys.executable


def run_engine_batch(model, images, work_dir, log=None):
    """Jalankan satu model atas banyak gambar sekaligus.

    Dijalankan satu per satu lewat _ENGINE_LOCK (lihat catatan di
    atas): prepare, inspeksi, dan grid berbagi satu work_dir, jadi
    tanpa lock mereka saling menghapus staging/output.

    Args:
        model: salah satu dari MODELS.
        images: dict nama -> np.ndarray BGR uint8.
        work_dir: folder kerja engine (cache repo + bobot + staging).
        log: callable(str) untuk meneruskan baris log engine, opsional.

    Returns:
        dict nama -> np.ndarray BGR uint8 hasil x4.

    Raises:
        RuntimeError: bila engine gagal (log disertakan di pesan).
    """
    with _ENGINE_LOCK:
        return _run_engine_batch_inner(model, images, work_dir, log=log)


def _run_engine_batch_inner(model, images, work_dir, log=None):
    """Isi asli run_engine_batch (lihat wrapper di atas)."""
    if model not in MODELS:
        raise ValueError(f"model engine tidak dikenal: {model}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_git_locks(work_dir)
    staging = work_dir / "staging_in"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    # Stage under real .png file names.  Callers key images by hole ID
    # ("H01", ...), which carries no extension, and cv2.imwrite cannot
    # pick an encoder without one (it raises, which used to kill every
    # official model in grid batches while the "_prepare.png" dummy
    # sailed through).  Keep the mapping so results come back under
    # the caller's own keys.
    staged = {}
    for name, img in images.items():
        if img is None or img.size == 0:
            raise ValueError(f"gambar kosong untuk '{name}'")
        fname = name if name.lower().endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        ) else f"{name}.png"
        staged[fname] = name
        if not cv2.imwrite(str(staging / fname), img):
            raise RuntimeError(f"gagal menulis file staging '{fname}'")

    assembled = _build.assemble(model)
    if model == "EDSR":
        script = assembled  # path ke edsr_script.py, dipakai apa adanya
    else:
        script_path = work_dir / f"script_{model}.py"
        script_path.write_text(assembled, encoding="utf-8")
        script = str(script_path)
    out_dir = work_dir / "output"
    # Drop stale outputs from earlier runs so a missing output can
    # never be masked by an old file with the same name.
    for fname in staged:
        stale = out_dir / fname
        if stale.exists():
            stale.unlink()

    env = dict(os.environ)
    env["SR_WORK_DIR"] = str(work_dir)
    env["SR_INPUT_DIR"] = str(staging)
    if not shutil.which("wget"):
        env["PATH"] = str(_ENGINE_DIR / "shims") + os.pathsep + env.get("PATH", "")

    banner = (f"[sr_engine] {model}: menjalankan engine "
              f"({len(images)} gambar, python={_python_exe()})")
    print(banner, flush=True)
    if log:
        log(banner)
    proc = subprocess.Popen(
        [_python_exe(), script],
        cwd=str(work_dir), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    tail = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
        print(f"[sr_engine] {line}", flush=True)
        if log:
            log(f"[sr_engine] {line}")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(
            f"Engine SR {model} gagal (rc={rc}). Log terakhir:\n"
            + "\n".join(tail[-15:])
        )

    results = {}
    for fname, name in staged.items():
        p = out_dir / fname
        if not p.exists():
            raise RuntimeError(
                f"Engine SR {model} tidak menghasilkan keluaran untuk "
                f"'{name}'. Log terakhir:\n" + "\n".join(tail[-15:])
            )
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Keluaran engine tidak terbaca: {p}")
        results[name] = img
    return results


def prepare_model(model, work_dir, log=None):
    """Trigger the one-time repo + weights download for a model.

    Runs the engine once on a tiny dummy image so the official repo
    and weights land in the cache under ``work_dir``; the output is
    discarded. Raises RuntimeError on failure (e.g. a dead weights
    host) so the caller can show the real reason.
    """
    dummy = {"_prepare.png": np.full((16, 16, 3), 128, dtype=np.uint8)}
    run_engine_batch(model, dummy, work_dir, log=log)
    return True
