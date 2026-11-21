"""Titik masuk UI 3 tahap (Kalibrasi - Pengukuran - Pengetesan).

Jalankan:  python main3.py
UI lama tetap tersedia lewat main.py.
"""

import signal
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ui3.main_window import MainWindow3


def main() -> int:
    root = Path(__file__).resolve().parent
    app = QApplication(sys.argv)
    app.setApplicationName("Hole Metrology - 3 Tahap")

    window = MainWindow3(root)
    window.show()

    def handle_sigint(*_args):
        print("\n[INFO] Interrupt (Ctrl+C). Menutup dengan bersih...")
        window.controller.shutdown()
        app.quit()

    signal.signal(signal.SIGINT, handle_sigint)
    sigint_timer = QTimer()
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)

    app.aboutToQuit.connect(window.controller.shutdown)
    try:
        return app.exec()
    finally:
        window.controller.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
