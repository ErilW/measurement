import cv2
import tkinter as tk
from zoom_pan import ZoomPanController
from aruco import ArucoHandler
from utils import CameraUI

def main():
    cam = cv2.VideoCapture(0, cv2.CAP_MSMF)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUY2'))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    
    actual_w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Membuka Kamera Resolusi: {actual_w}x{actual_h}")
    
    # Initialize UI
    ui = CameraUI(cam)
    
    # Setup OpenCV Window
    cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
    
    # Initialize Zoom/Pan Controller
    zoom_pan = ZoomPanController(window_name="Frame")
    zoom_pan.attach()
    
    # Initialize Aruco Handler
    aruco_handler = ArucoHandler(dict_type=cv2.aruco.DICT_6X6_250)

    while True:
        try:
            ui.update()
        except tk.TclError:
            # Window Tkinter ditutup
            break

        ret, frame = cam.read()
        if not ret:
            break
        
        # Process Aruco logic
        aruco_handler.process_frame(frame)

        # Apply digital zoom and pan
        frame = zoom_pan.apply_zoom_and_pan(frame)
            
        cv2.imshow("Frame", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    ui.destroy()

if __name__ == "__main__":
    main()