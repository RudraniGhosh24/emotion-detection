#!/usr/bin/env python3
"""
Real-Time Emotion Detection using Raspberry Pi with Voice Command
BCA Capstone Project - Lovely Professional University (2019)

This is the main application that:
1. Provides a Tkinter GUI for user interaction
2. Uses voice commands (via microphone) to start/stop the camera
3. Captures live video from USB webcam
4. Detects faces using OpenCV Haar Cascades
5. Classifies emotions using a TensorFlow MobileNet model
6. Displays emotion labels on screen in real-time

Authors: Rudrani Ghosh, Prerna Kumari, Ankur Jha, Dinesh Reddy, Abhay Kumar
Supervisor: Dr. Narinder Singh Rana
"""

import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import numpy as np
import tensorflow as tf
import os
import threading
import speech_recognition as sr
from gtts import gTTS
from playsound import playsound
import tempfile


class EmotionDetectorApp:
    """Main Emotion Detection Application with GUI."""

    EMOTIONS = ["happy", "sad", "angry", "surprised", "neutral", "fearful", "disgusted"]

    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Emotion Detector")
        self.root.geometry("900x700")
        self.root.configure(bg="#2c3e50")

        # Model paths
        self.model_path = "models/retrained_graph.pb"
        self.labels_path = "models/retrained_labels.txt"

        # Load model
        self.model = None
        self.labels = []
        self.load_model()

        # Camera
        self.cap = None
        self.is_running = False

        # Voice recognition
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()

        # Build UI
        self.build_ui()

    def load_model(self):
        """Load the pre-trained TensorFlow model and labels."""
        if not os.path.exists(self.model_path):
            print(f"Warning: Model file not found at {self.model_path}")
            print("Please train the model first using train_model.py")
            return

        # Load labels
        if os.path.exists(self.labels_path):
            with open(self.labels_path, "r") as f:
                self.labels = [line.strip() for line in f.readlines()]

        # Load frozen graph
        with tf.io.gfile.GFile(self.model_path, "rb") as f:
            graph_def = tf.compat.v1.GraphDef()
            graph_def.ParseFromString(f.read())

        with tf.Graph().as_default() as graph:
            tf.import_graph_def(graph_def, name="")
            self.model = graph

        print("Model loaded successfully.")

    def build_ui(self):
        """Build the Tkinter user interface."""
        # Header
        header = tk.Label(
            self.root,
            text="Real-Time Emotion Detector",
            font=("Helvetica", 24, "bold"),
            bg="#2c3e50",
            fg="#ecf0f1",
        )
        header.pack(pady=10)

        # Subtitle
        subtitle = tk.Label(
            self.root,
            text="Say 'Start' to begin detection | Say 'Stop' to end",
            font=("Helvetica", 12),
            bg="#2c3e50",
            fg="#bdc3c7",
        )
        subtitle.pack(pady=5)

        # Video frame container
        self.video_frame = tk.Frame(self.root, bg="#1a1a1a", bd=2, relief=tk.SUNKEN)
        self.video_frame.pack(pady=10, padx=20)

        self.video_label = tk.Label(self.video_frame, bg="#1a1a1a")
        self.video_label.pack()

        # Control buttons
        btn_frame = tk.Frame(self.root, bg="#2c3e50")
        btn_frame.pack(pady=10)

        self.start_btn = tk.Button(
            btn_frame,
            text="Start Camera",
            command=self.start_camera,
            font=("Helvetica", 12, "bold"),
            bg="#27ae60",
            fg="white",
            width=15,
            height=2,
        )
        self.start_btn.pack(side=tk.LEFT, padx=10)

        self.stop_btn = tk.Button(
            btn_frame,
            text="Stop Camera",
            command=self.stop_camera,
            font=("Helvetica", 12, "bold"),
            bg="#e74c3c",
            fg="white",
            width=15,
            height=2,
            state=tk.DISABLED,
        )
        self.stop_btn.pack(side=tk.LEFT, padx=10)

        self.voice_btn = tk.Button(
            btn_frame,
            text="Voice Command",
            command=self.listen_for_command,
            font=("Helvetica", 12, "bold"),
            bg="#3498db",
            fg="white",
            width=15,
            height=2,
        )
        self.voice_btn.pack(side=tk.LEFT, padx=10)

        # Status bar
        self.status_var = tk.StringVar(value="Ready. Click 'Start Camera' or say 'Start'.")
        self.status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Helvetica", 10),
            bg="#34495e",
            fg="#ecf0f1",
            anchor=tk.W,
            padx=10,
            pady=5,
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        # Emotion display
        self.emotion_var = tk.StringVar(value="No face detected")
        self.emotion_label = tk.Label(
            self.root,
            textvariable=self.emotion_var,
            font=("Helvetica", 18, "bold"),
            bg="#2c3e50",
            fg="#f1c40f",
        )
        self.emotion_label.pack(pady=10)

    def speak(self, text):
        """Text-to-speech using Google TTS."""
        try:
            tts = gTTS(text=text, lang="en")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                temp_path = fp.name
            tts.save(temp_path)
            playsound(temp_path)
            os.remove(temp_path)
        except Exception as e:
            print(f"TTS Error: {e}")

    def listen_for_command(self):
        """Listen for voice commands to start/stop detection."""
        self.status_var.set("Listening... Speak now.")
        self.root.update()

        def listen():
            try:
                with self.microphone as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                    audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=3)

                command = self.recognizer.recognize_google(audio).lower()
                self.status_var.set(f"Heard: '{command}'")

                if "start" in command or "begin" in command:
                    self.root.after(0, self.start_camera)
                    self.speak("Starting emotion detection.")
                elif "stop" in command or "end" in command or "quit" in command:
                    self.root.after(0, self.stop_camera)
                    self.speak("Stopping emotion detection.")
                else:
                    self.status_var.set(f"Unknown command: '{command}'. Try 'Start' or 'Stop'.")
                    self.speak("I did not understand. Please say start or stop.")

            except sr.WaitTimeoutError:
                self.status_var.set("No speech detected. Try again.")
            except sr.UnknownValueError:
                self.status_var.set("Could not understand audio. Try again.")
            except sr.RequestError:
                self.status_var.set("Speech recognition service unavailable.")

        threading.Thread(target=listen, daemon=True).start()

    def start_camera(self):
        """Start the webcam and emotion detection loop."""
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open webcam.")
                self.cap = None
                return

        self.is_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set("Camera active. Detecting emotions...")
        self.detect_emotions()

    def stop_camera(self):
        """Stop the webcam and detection loop."""
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Camera stopped.")
        self.emotion_var.set("No face detected")

        if self.cap:
            self.cap.release()
            self.cap = None

        # Clear the video label
        self.video_label.config(image="")

    def preprocess_image(self, img):
        """Preprocess image for model input (MobileNet expects 224x224)."""
        img = cv2.resize(img, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)

    def predict_emotion(self, face_img):
        """Predict emotion from a cropped face image."""
        if self.model is None:
            return "Model not loaded", 0.0

        input_data = self.preprocess_image(face_img)

        with tf.compat.v1.Session(graph=self.model) as sess:
            input_tensor = self.model.get_tensor_by_name("input:0")
            output_tensor = self.model.get_tensor_by_name("final_result:0")
            predictions = sess.run(output_tensor, feed_dict={input_tensor: input_data})

        pred_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][pred_idx])
        emotion = self.labels[pred_idx] if pred_idx < len(self.labels) else "unknown"

        return emotion, confidence

    def detect_emotions(self):
        """Main detection loop: capture frame, detect face, classify emotion."""
        if not self.is_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(10, self.detect_emotions)
            return

        # Load Haar Cascade for face detection
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        detected_emotion = "No face detected"
        max_confidence = 0.0

        for (x, y, w, h) in faces:
            # Draw green bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Extract face ROI
            face_roi = frame[y : y + h, x : x + w]

            if self.model is not None and face_roi.size > 0:
                emotion, confidence = self.predict_emotion(face_roi)

                if confidence > max_confidence:
                    max_confidence = confidence
                    detected_emotion = f"{emotion} ({confidence * 100:.1f}%)"

                # Draw emotion label above the box
                label = f"{emotion}: {confidence * 100:.1f}%"
                cv2.rectangle(frame, (x, y - 25), (x + len(label) * 10, y), (0, 255, 0), -1)
                cv2.putText(
                    frame,
                    label,
                    (x + 5, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    1,
                )

        # Update emotion display
        self.emotion_var.set(detected_emotion)

        # Convert frame for Tkinter display
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (640, 480))
        img = tk.PhotoImage(data=cv2.imencode(".ppm", frame)[1].tobytes())
        self.video_label.config(image=img)
        self.video_label.image = img

        # Schedule next frame
        self.root.after(15, self.detect_emotions)


def main():
    """Entry point."""
    root = tk.Tk()
    app = EmotionDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
