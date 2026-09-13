import cv2

class ZoomPanController:
    def __init__(self, window_name="Frame", max_zoom=50.0):
        self.window_name = window_name
        self.max_zoom = max_zoom
        self.zoom_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.is_dragging = False
        self.last_mouse_x = 0
        self.last_mouse_y = 0
        
    def attach(self):
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:  # scroll up
                self.zoom_scale *= 1.1
            else:          # scroll down
                self.zoom_scale /= 1.1
            # Limit zoom
            self.zoom_scale = max(1.0, min(self.zoom_scale, self.max_zoom))
            if self.zoom_scale <= 1.0:
                self.pan_x = 0.0
                self.pan_y = 0.0
                
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.is_dragging = True
            self.last_mouse_x = x
            self.last_mouse_y = y
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.is_dragging and self.zoom_scale > 1.0:
                dx = x - self.last_mouse_x
                dy = y - self.last_mouse_y
                
                # Since the displayed image is zoomed, the mouse movement corresponds to 
                # less movement in the original image coordinates.
                self.pan_x -= dx / self.zoom_scale
                self.pan_y -= dy / self.zoom_scale
                
                self.last_mouse_x = x
                self.last_mouse_y = y
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.is_dragging = False

    def apply_zoom_and_pan(self, frame):
        if self.zoom_scale <= 1.0:
            return frame
            
        h, w = frame.shape[:2]
        radius_x, radius_y = w / (2 * self.zoom_scale), h / (2 * self.zoom_scale)
        
        # Max pan allowed so we don't see black borders
        max_pan_x = w / 2 - radius_x
        max_pan_y = h / 2 - radius_y
        
        # Clamp pan_x and pan_y
        self.pan_x = max(-max_pan_x, min(self.pan_x, max_pan_x))
        self.pan_y = max(-max_pan_y, min(self.pan_y, max_pan_y))
        
        center_x = w / 2 + self.pan_x
        center_y = h / 2 + self.pan_y
        
        min_x, max_x = int(center_x - radius_x), int(center_x + radius_x)
        min_y, max_y = int(center_y - radius_y), int(center_y + radius_y)
        
        # Ensure we don't go out of bounds due to rounding errors
        min_x, max_x = max(0, min_x), min(w, max_x)
        min_y, max_y = max(0, min_y), min(h, max_y)
        
        cropped = frame[min_y:max_y, min_x:max_x]
        return cv2.resize(cropped, (w, h))

    def get_original_coordinates(self, x, y, w, h):
        if self.zoom_scale <= 1.0:
            return x, y
        
        radius_x, radius_y = w / (2 * self.zoom_scale), h / (2 * self.zoom_scale)
        max_pan_x = w / 2 - radius_x
        max_pan_y = h / 2 - radius_y
        
        pan_x_clamped = max(-max_pan_x, min(self.pan_x, max_pan_x))
        pan_y_clamped = max(-max_pan_y, min(self.pan_y, max_pan_y))
        
        center_x = w / 2 + pan_x_clamped
        center_y = h / 2 + pan_y_clamped
        
        min_x, max_x = int(center_x - radius_x), int(center_x + radius_x)
        min_y, max_y = int(center_y - radius_y), int(center_y + radius_y)
        
        min_x, max_x = max(0, min_x), min(w, max_x)
        min_y, max_y = max(0, min_y), min(h, max_y)
        
        crop_w = max_x - min_x
        crop_h = max_y - min_y
        
        orig_x = min_x + (x * crop_w / w)
        orig_y = min_y + (y * crop_h / h)
        
        return orig_x, orig_y
