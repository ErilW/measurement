"""
Camera Capture Tool
- Capture langsung 3840x2160
- Menampilkan live feed kamera dengan panel setting (CameraUI)
- Tekan SPACE untuk ambil gambar, disimpan sebagai 1.png, 2.png, dst
- Tekan Q atau ESC untuk keluar

Usage:
    python capture.py
"""

import os
import cv2
from utils import CameraUI


# ============================================================
# Fixed acquisition configuration
# ============================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160
OUTPUT_DIR = "captures"


def get_next_index(output_dir):
    """Cari index berikutnya berdasarkan file yang sudah ada di folder."""
    existing = []

    for f in os.listdir(output_dir):
        name, ext = os.path.splitext(f)

        if ext.lower() == ".png" and name.isdigit():
            existing.append(int(name))

    return max(existing) + 1 if existing else 1


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ========================================================
    # Camera
    # ========================================================

    cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not cam.isOpened():
        print(f"Error: Tidak bisa membuka kamera index {CAMERA_INDEX}")
        return

    # Sama seperti pipeline 4K lainnya.
    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"YUY2"),
    )
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Jangan percaya cam.set() begitu saja.
    actual_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("=" * 60)
    print("CAMERA ACQUISITION")
    print("=" * 60)
    print(f"Requested resolution : {FRAME_WIDTH} x {FRAME_HEIGHT}")
    print(f"Actual resolution    : {actual_width} x {actual_height}")

    # Fail-fast supaya tidak pernah diam-diam capture 1080p lagi.
    if actual_width != FRAME_WIDTH or actual_height != FRAME_HEIGHT:
        print()
        print(
            "[ERROR] Kamera tidak memberikan resolusi "
            f"{FRAME_WIDTH}x{FRAME_HEIGHT}."
        )
        print(
            f"[ERROR] Actual resolution: "
            f"{actual_width}x{actual_height}"
        )
        print("[ERROR] Capture dibatalkan.")

        cam.release()
        return

    print("[OK] Kamera berjalan pada 3840x2160.")
    print("=" * 60)

    # ========================================================
    # UI
    # ========================================================

    ui = CameraUI(cam)

    counter = get_next_index(OUTPUT_DIR)

    action = {
        "capture": False,
        "quit": False,
    }

    def on_tk_key(event):
        if event.keysym == "space":
            action["capture"] = True
        elif event.keysym in ("q", "Escape"):
            action["quit"] = True

    ui.root.bind("<Key>", on_tk_key)

    print()
    print("=" * 60)
    print("CAMERA CAPTURE")
    print("=" * 60)
    print(f"Camera        : {CAMERA_INDEX}")
    print(f"Resolution    : {actual_width} x {actual_height}")
    print(f"Output folder : {os.path.abspath(OUTPUT_DIR)}")
    print(f"Next image    : {counter}.png")
    print()
    print("SPACE = Capture")
    print("Q/ESC = Quit")
    print("=" * 60)

    window_name = "Camera Capture 4K - SPACE to capture, Q to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cam.read()

            if not ret:
                print("[ERROR] Gagal membaca frame dari kamera.")
                break

            # Safety kedua:
            # frame yang benar-benar diterima HARUS 3840x2160.
            h, w = frame.shape[:2]

            if w != FRAME_WIDTH or h != FRAME_HEIGHT:
                print(
                    "[ERROR] Frame resolution berubah: "
                    f"{w}x{h}, expected "
                    f"{FRAME_WIDTH}x{FRAME_HEIGHT}."
                )
                break

            # =================================================
            # Display only
            # =================================================

            display = frame.copy()

            info_text = (
                f"{w}x{h} | "
                f"Next: {counter}.png | "
                f"Output: {OUTPUT_DIR}"
            )

            cv2.putText(
                display,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                "SPACE=Capture | Q=Quit",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
            )

            cv2.imshow(window_name, display)

            try:
                ui.update()
            except Exception:
                pass

            key = cv2.waitKey(1) & 0xFF

            should_capture = (
                key == 32
                or action["capture"]
            )

            should_quit = (
                key in (ord("q"), 27)
                or action["quit"]
            )

            action["capture"] = False
            action["quit"] = False

            # =================================================
            # Save ORIGINAL 4K frame
            # =================================================

            if should_capture:
                filename = os.path.join(
                    OUTPUT_DIR,
                    f"{counter}.png",
                )

                success = cv2.imwrite(filename, frame)

                if success:
                    print(
                        f"[CAPTURED] {filename} "
                        f"({w}x{h})"
                    )
                    counter += 1
                else:
                    print(
                        f"[ERROR] Gagal menyimpan {filename}"
                    )

            elif should_quit:
                print("\nKeluar...")
                break

    finally:
        cam.release()
        cv2.destroyAllWindows()

        try:
            ui.destroy()
        except Exception:
            pass

        print(
            f"Total gambar tersimpan: {counter - 1}"
        )


if __name__ == "__main__":
    main()