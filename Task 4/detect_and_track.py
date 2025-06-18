import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
from sort import Tracker
import threading
import os
import time

class ObjectTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection & Tracking")
        self.root.geometry("800x600")

        self.video_label = tk.Label(root)
        self.video_label.pack()

        # Buttons and checkbox
        self.browse_btn = ttk.Button(root, text="📁 Browse Video", command=self.browse_video)
        self.browse_btn.pack(pady=5)

        self.start_btn = ttk.Button(root, text="▶️ Start Webcam", command=self.start_webcam)
        self.start_btn.pack(pady=5)

        self.stop_btn = ttk.Button(root, text="⏹️ Stop", command=self.stop_camera, state=tk.DISABLED)
        self.stop_btn.pack(pady=5)

        self.save_video_var = tk.BooleanVar(value=True)
        self.save_checkbox = ttk.Checkbutton(root, text="💾 Save Output Video", variable=self.save_video_var)
        self.save_checkbox.pack(pady=5)

        # Variables
        self.running = False
        self.cap = None
        self.model = YOLO("yolov8n.pt")
        self.tracker = Tracker()
        self.video_path = None
        self.out_writer = None
        self.save_path = None
        self.class_names = self.model.names

    def browse_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
        if self.video_path:
            self.start_camera(video_mode=True)

    def start_webcam(self):
        self.video_path = None
        self.start_camera(video_mode=False)

    def start_camera(self, video_mode=False):
        self.running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.browse_btn.config(state=tk.DISABLED)

        if video_mode and self.video_path:
            self.cap = cv2.VideoCapture(self.video_path)
        else:
            self.cap = cv2.VideoCapture(0)

        # Prepare writer if checkbox is enabled
        self.out_writer = None
        if self.save_video_var.get():
            output_dir = "SavedVideos"
            os.makedirs(output_dir, exist_ok=True)
            timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"tracking_output_{timestamp}.avi"
            self.save_path = os.path.join(output_dir, filename)
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 20
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.out_writer = cv2.VideoWriter(self.save_path, fourcc, fps, (width, height))

        threading.Thread(target=self.process_video).start()

    def stop_camera(self):
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.browse_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        if self.cap:
            self.cap.release()
        if self.out_writer:
            self.out_writer.release()
            print(f"🎬 Video saved to: {self.save_path}" if self.save_path else "Video not saved.")

    def process_video(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            results = self.model(frame)[0]

            detections = []
            classes = []
            for box in results.boxes.data:
                x1, y1, x2, y2, conf, cls = box
                detections.append([int(x1), int(y1), int(x2), int(y2)])
                classes.append(int(cls.item()))

            tracked = self.tracker.update(detections)

            for i, (x1, y1, x2, y2, tid) in enumerate(tracked):
                label = f"ID: {tid}"
                if i < len(classes):
                    class_name = self.class_names.get(classes[i], "object")
                    label = f"{class_name} | {label}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Save video frame if needed
            if self.out_writer:
                self.out_writer.write(frame)

            # Show in GUI
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        if self.cap:
            self.cap.release()
        if self.out_writer:
            self.out_writer.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectTrackerApp(root)
    root.mainloop()
