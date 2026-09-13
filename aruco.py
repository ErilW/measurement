import cv2
import numpy as np

class ArucoHandler:
    def __init__(self, dict_type=cv2.aruco.DICT_6X6_250, marker_size_mm=20.0):
        self.arucoDict = cv2.aruco.getPredefinedDictionary(dict_type)
        self.arucoParams = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.arucoDict, self.arucoParams)
        self.marker_size_mm = marker_size_mm

    def process_frame(self, frame):
        corners, ids, rejectedImgPoints = self.detector.detectMarkers(frame)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            
            for i, corner in enumerate(corners):
                marker_id = ids.ravel()[i]
                pts = corner[0]
                
                # Hitung panjang ke-4 sisi marker (dalam piksel)
                side1 = np.linalg.norm(pts[0] - pts[1])
                side2 = np.linalg.norm(pts[1] - pts[2])
                side3 = np.linalg.norm(pts[2] - pts[3])
                side4 = np.linalg.norm(pts[3] - pts[0])
                
                # Rata-rata panjang sisi dalam piksel
                avg_side_pixels = (side1 + side2 + side3 + side4) / 4.0
                
                # Hitung piksel per mm (P/M)
                pixel_per_mm = avg_side_pixels / self.marker_size_mm
                mm_per_pixel = self.marker_size_mm / avg_side_pixels
                
                # Ambil titik tengah untuk meletakkan teks
                c_x = int((pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) / 4)
                c_y = int((pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4)
                
                # Tuliskan nilai P/M dan mm/pixel
                text1 = f"Local px/mm: {pixel_per_mm:.2f} | Local mm/px: {mm_per_pixel:.3f}"
                
                # Gambar teks di atas marker
                cv2.putText(frame, text1, (c_x - 50, c_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
        return corners, ids
