from pathlib import Path
import sys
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
    app.aboutToQuit.connect(controller.shutdown)
    return app.exec()

if __name__ == "__main__":
    raise SystemExit(main())
