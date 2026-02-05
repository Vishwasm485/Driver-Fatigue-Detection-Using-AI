import customtkinter as ctk
import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import math
import pygame
from PIL import Image, ImageTk

# ------------------ AUDIO SETUP ------------------
pygame.mixer.init()

def play_alert():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load(r"C:\Users\VISHWAS M\Downloads\warning-alarm-loop-1-279206.mp3")
        pygame.mixer.music.play()

# ------------------ MEDIAPIPE SETUP ------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

NOSE_TIP = 1
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

EAR_THRESHOLD = 0.25
DROWSY_TIME = 2.0
HEAD_TURN_THRESHOLD = 35

running = False
drowsy_start = None
last_alert_time = 0

# ------------------ HELPER FUNCTIONS ------------------
def eye_aspect_ratio(eye):
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ------------------ VIDEO THREAD ------------------
def start_detection():
    global running, drowsy_start, last_alert_time
    running = True
    cap = cv2.VideoCapture(1)

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        status = "ALERT"
        color = "green"
        current_time = time.time()

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                left_eye, right_eye = [], []

                for idx in LEFT_EYE:
                    lm = face_landmarks.landmark[idx]
                    left_eye.append((int(lm.x * w), int(lm.y * h)))

                for idx in RIGHT_EYE:
                    lm = face_landmarks.landmark[idx]
                    right_eye.append((int(lm.x * w), int(lm.y * h)))

                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2

                # -------- DROWSINESS --------
                if ear < EAR_THRESHOLD:
                    if drowsy_start is None:
                        drowsy_start = current_time
                    elif current_time - drowsy_start > DROWSY_TIME:
                        status = "DROWSY"
                        color = "red"
                        if current_time - last_alert_time > 2:
                            play_alert()
                            last_alert_time = current_time
                else:
                    drowsy_start = None

                # -------- DISTRACTION --------
                nose = face_landmarks.landmark[NOSE_TIP]
                left = face_landmarks.landmark[LEFT_CHEEK]
                right = face_landmarks.landmark[RIGHT_CHEEK]

                nose_x = int(nose.x * w)
                center_x = int((left.x + right.x) / 2 * w)

                if abs(nose_x - center_x) > HEAD_TURN_THRESHOLD:
                    status = "DISTRACTED"
                    color = "red"
                    if current_time - last_alert_time > 2:
                        play_alert()
                        last_alert_time = current_time

        status_label.configure(text=f"Status: {status}", text_color=color)

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = img.resize((640, 480))
        imgtk = ImageTk.PhotoImage(image=img)
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    cap.release()

def stop_detection():
    global running
    running = False
    pygame.mixer.music.stop()
    status_label.configure(text="Status: STOPPED", text_color="gray")

# ------------------ UI SETUP ------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Driver Drowsiness & Distraction Detection")
app.geometry("900x650")

title = ctk.CTkLabel(
    app,
    text="Driver Drowsiness and Distraction Detection System",
    font=("Arial", 20, "bold")
)
title.pack(pady=10)

video_label = ctk.CTkLabel(app, text="")
video_label.pack(pady=10)

status_label = ctk.CTkLabel(
    app,
    text="Status: STOPPED",
    font=("Arial", 16, "bold"),
    text_color="gray"
)
status_label.pack(pady=10)

btn_frame = ctk.CTkFrame(app)
btn_frame.pack(pady=20)

start_btn = ctk.CTkButton(
    btn_frame,
    text="Start Monitoring",
    command=lambda: threading.Thread(target=start_detection, daemon=True).start()
)
start_btn.grid(row=0, column=0, padx=20)

stop_btn = ctk.CTkButton(
    btn_frame,
    text="Stop",
    fg_color="red",
    command=stop_detection
)
stop_btn.grid(row=0, column=1, padx=20)

app.mainloop()
