"""
LEVEL 2 - MobileNetV2 Real-Time Face Recognition
Run this on Raspberry Pi after transferring the trained model
"""

import cv2
import numpy as np
import pickle
import time
import os
from collections import deque

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[ERROR] TensorFlow not found")
    exit(1)

try:
    import pyttsx3
    tts_engine = pyttsx3.init()
    tts_engine.setProperty("rate", 150)
    TTS_AVAILABLE = True
    print("[INFO] Audio feedback enabled")
except Exception:
    TTS_AVAILABLE = False
    print("[WARN] pyttsx3 not available — audio disabled")

try:
    from picamera2 import Picamera2
    PICAMERA = True
except ImportError:
    PICAMERA = False
    print("[WARN] picamera2 not found — using USB camera")

# ─────────────────────────────────────────
IMG_SIZE          = 96              # MobileNetV2 input size
CONFIDENCE_THRESH = 0.80
FRAME_SKIP        = 3
ANNOUNCE_COOLDOWN = 5
MODEL_PATH        = "models_level2/best_model_level2.h5"
ENCODER_PATH      = "models_level2/label_encoder.pkl"
# ─────────────────────────────────────────


class Level2Recognizer:

    def __init__(self):
        print("[INFO] Loading MobileNetV2 model...")
        self.model = load_model(MODEL_PATH)
        print("[INFO] Model loaded successfully!")

        with open(ENCODER_PATH, "rb") as f:
            self.le = pickle.load(f)

        self.classes     = self.le.classes_
        self.num_classes = len(self.classes)
        print(f"[INFO] Classes: {self.classes}")

        # Face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # Smoothing and cooldown
        self.pred_buffer    = deque(maxlen=5)
        self.last_announced = {}
        self.fps_buffer     = deque(maxlen=30)

    def preprocess_face(self, face_img):
        """
        MobileNetV2 preprocessing:
        - Resize to 96×96
        - Normalize to [-1, 1] range (NOT [0,1] like Level 1)
        """
        resized = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
        norm    = (resized.astype("float32") / 127.5) - 1.0
        return np.expand_dims(norm, axis=0)  # (1, 96, 96, 3)

    def predict_face(self, face_img):
        preprocessed = self.preprocess_face(face_img)
        proba        = self.model.predict(preprocessed, verbose=0)[0]
        class_idx    = np.argmax(proba)
        confidence   = float(proba[class_idx])
        name         = self.classes[class_idx]
        return name, confidence, proba

    def smooth_prediction(self, name, confidence):
        self.pred_buffer.append((name, confidence))
        name_counts = {}
        for n, c in self.pred_buffer:
            name_counts[n] = name_counts.get(n, 0) + 1
        best_name = max(name_counts, key=name_counts.get)
        avg_conf  = np.mean([c for n, c in self.pred_buffer
                             if n == best_name])
        return best_name, avg_conf

    def announce(self, name):
        if not TTS_AVAILABLE:
            return
        now  = time.time()
        last = self.last_announced.get(name, 0)
        if now - last > ANNOUNCE_COOLDOWN:
            self.last_announced[name] = now
            if name == "Unknown":
                msg = "Unknown person detected in front of you"
            else:
                msg = f"{name} is in front of you"
            tts_engine.say(msg)
            tts_engine.runAndWait()

    def draw(self, frame, faces_data, fps):
        for (x, y, w, h, name, conf) in faces_data:
            is_known = conf >= CONFIDENCE_THRESH
            color    = (0, 200, 0) if is_known else (0, 0, 220)
            label    = (f"{name} {conf*100:.0f}%"
                        if is_known else f"Unknown {conf*100:.0f}%")

            # Bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Label background
            (lw, lh), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1
            )
            cv2.rectangle(frame,
                         (x, y-lh-12), (x+lw+8, y),
                         color, -1)
            cv2.putText(frame, label, (x+4, y-5),
                       cv2.FONT_HERSHEY_DUPLEX, 0.6,
                       (255, 255, 255), 1)

            # Status text below box
            status = "AUTHORIZED" if is_known else "UNKNOWN"
            s_color = (0, 255, 0) if is_known else (0, 0, 255)
            cv2.putText(frame, status, (x, y+h+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       s_color, 1)

        # FPS and model info
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "LEVEL 2 | MobileNetV2 Transfer Learning",
                   (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(frame, f"Classes: {', '.join(self.classes)}",
                   (10, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        return frame

    def run(self):
        # Start camera
        if PICAMERA:
            picam2 = Picamera2()
            picam2.configure(picam2.create_preview_configuration(
                main={"format": "RGB888", "size": (640, 480)}
            ))
            picam2.start()
            time.sleep(1)
            print("[INFO] PiCamera2 started.")
        else:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print("[INFO] USB Camera started.")

        print("[INFO] Running Level 2 MobileNetV2 recognition.")
        print("[INFO] Press 'q' to quit.\n")

        frame_count  = 0
        cached_faces = []

        while True:
            t0 = time.time()

            # Capture frame
            if PICAMERA:
                frame_rgb = picam2.capture_array()
                frame     = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            else:
                ret, frame = cap.read()
                if not ret:
                    break

            # Process every FRAME_SKIP frames
            if frame_count % FRAME_SKIP == 0:
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1,
                    minNeighbors=5, minSize=(60, 60)
                )

                cached_faces = []
                for (x, y, w, h) in faces:
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi.size == 0:
                        continue

                    name, conf, _ = self.predict_face(face_roi)
                    name, conf    = self.smooth_prediction(name, conf)
                    cached_faces.append((x, y, w, h, name, conf))

                    # Audio feedback for visually impaired
                    if conf >= CONFIDENCE_THRESH:
                        self.announce(name)
                    else:
                        self.announce("Unknown")

            # Draw results on every frame
            self.fps_buffer.append(time.time() - t0)
            fps   = 1.0 / (sum(self.fps_buffer) / len(self.fps_buffer))
            frame = self.draw(frame, cached_faces, fps)

            cv2.imshow("Level 2 — MobileNetV2 Face Recognition", frame)
            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Cleanup
        if PICAMERA:
            picam2.stop()
        else:
            cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Stopped.")


if __name__ == "__main__":
    recognizer = Level2Recognizer()
    recognizer.run()
