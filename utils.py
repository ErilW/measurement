import tkinter as tk
import json
import os
import cv2

class CameraUI:
    def __init__(self, cam):
        self.cam = cam
        self.root = tk.Tk()
        self.root.title("Camera Settings")
        self.root.geometry("400x650")
        
        self.autofocus_var = tk.IntVar(value=1)
        
        self._build_ui()
        self.load_config()
        
    def _build_ui(self):
        chk_autofocus = tk.Checkbutton(self.root, text="Auto Focus", variable=self.autofocus_var, command=self.set_autofocus)
        chk_autofocus.pack(pady=5)
        
        self.scale_focus = tk.Scale(self.root, from_=0, to=1000, orient=tk.HORIZONTAL, label="Focus (Manual)", command=self.set_focus, length=300)
        self.scale_focus.pack(pady=5)
        
        self.scale_brightness = tk.Scale(self.root, from_=-255, to=255, orient=tk.HORIZONTAL, label="Brightness", command=self.set_brightness, length=300)
        self.scale_brightness.pack(pady=5)
        
        self.scale_contrast = tk.Scale(self.root, from_=0, to=255, orient=tk.HORIZONTAL, label="Contrast", command=self.set_contrast, length=300)
        self.scale_contrast.pack(pady=5)
        
        self.scale_saturation = tk.Scale(self.root, from_=0, to=255, orient=tk.HORIZONTAL, label="Saturation", command=self.set_saturation, length=300)
        self.scale_saturation.pack(pady=5)
        
        self.scale_exposure = tk.Scale(self.root, from_=-10, to=0, orient=tk.HORIZONTAL, label="Exposure", command=self.set_exposure, length=300)
        self.scale_exposure.pack(pady=5)
        
        self.scale_zoom_hw = tk.Scale(self.root, from_=0, to=10, orient=tk.HORIZONTAL, label="HW Zoom (If Supported)", command=self.set_zoom_hw, length=300)
        self.scale_zoom_hw.pack(pady=5)
        
        btn_save = tk.Button(self.root, text="Save Configuration", command=self.save_config)
        btn_save.pack(pady=10)

    def set_focus(self, val):
        self.cam.set(cv2.CAP_PROP_FOCUS, float(val))

    def set_autofocus(self):
        self.cam.set(cv2.CAP_PROP_AUTOFOCUS, float(self.autofocus_var.get()))

    def set_brightness(self, val):
        self.cam.set(cv2.CAP_PROP_BRIGHTNESS, float(val))

    def set_contrast(self, val):
        self.cam.set(cv2.CAP_PROP_CONTRAST, float(val))

    def set_saturation(self, val):
        self.cam.set(cv2.CAP_PROP_SATURATION, float(val))

    def set_exposure(self, val):
        self.cam.set(cv2.CAP_PROP_EXPOSURE, float(val))

    def set_zoom_hw(self, val):
        self.cam.set(cv2.CAP_PROP_ZOOM, float(val))

    def save_config(self):
        config = {
            "autofocus": self.autofocus_var.get(),
            "focus": self.scale_focus.get(),
            "brightness": self.scale_brightness.get(),
            "contrast": self.scale_contrast.get(),
            "saturation": self.scale_saturation.get(),
            "exposure": self.scale_exposure.get(),
            "zoom_hw": self.scale_zoom_hw.get()
        }
        with open("camera_config.json", "w") as f:
            json.dump(config, f, indent=4)
        print("Configuration saved to camera_config.json")

    def load_config(self):
        if os.path.exists("camera_config.json"):
            try:
                with open("camera_config.json", "r") as f:
                    config = json.load(f)
                
                self.autofocus_var.set(config.get("autofocus", 1))
                self.scale_focus.set(config.get("focus", 0))
                self.scale_brightness.set(config.get("brightness", 0))
                self.scale_contrast.set(config.get("contrast", 32))
                self.scale_saturation.set(config.get("saturation", 64))
                self.scale_exposure.set(config.get("exposure", -5))
                self.scale_zoom_hw.set(config.get("zoom_hw", 0))
                
                self.set_autofocus()
                self.set_focus(config.get("focus", 0))
                self.set_brightness(config.get("brightness", 0))
                self.set_contrast(config.get("contrast", 32))
                self.set_saturation(config.get("saturation", 64))
                self.set_exposure(config.get("exposure", -5))
                self.set_zoom_hw(config.get("zoom_hw", 0))
                
                print("Configuration loaded from camera_config.json")
            except Exception as e:
                print(f"Error loading config: {e}")
                
    def update(self):
        self.root.update()
        
    def destroy(self):
        try:
            self.root.destroy()
        except:
            pass
