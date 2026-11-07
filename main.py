import sys
import signal
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from ui.app_controller import AppController
from ui.main_window import MainWindow

def main():
    root = Path(__file__).resolve().parent
    app = QApplication(sys.argv)
    app.setApplicationName("Hole Metrology")

    controller = AppController(root)
    window = MainWindow(controller)
    window.show()

    # 1. Enable immediate Ctrl+C handling from console/terminal
    def handle_sigint(*args):
        print("\n[INFO] Interrupt signal received (Ctrl+C). Terminating gracefully...")
        controller.shutdown()
        app.quit()

    signal.signal(signal.SIGINT, handle_sigint)

    # 2. Periodic QTimer to allow Python interpreter to process Windows SIGINT signals
    sigint_timer = QTimer()
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)

    # 3. Clean shutdown on application exit
    app.aboutToQuit.connect(controller.shutdown)

    try:
        ret = app.exec()
    finally:
        controller.shutdown()

    return ret

if __name__ == "__main__":
    raise SystemExit(main())
