"""Genera una imagen con los keypoints de MediaPipe dibujados sobre frames
de un video de ejemplo, para verificar visualmente que la extracción funciona."""

import os
import cv2
import numpy as np
import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

VIDEO_PATH = None
for f in os.listdir("/home/marco/dataset_lsp/duele"):
    if f.lower().endswith(".mp4"):
        VIDEO_PATH = os.path.join("/home/marco/dataset_lsp/duele", f)
        break

OUT_PATH = "/home/marco/lsp_project/demo_landmarks.png"

cap = cv2.VideoCapture(VIDEO_PATH)
frames = []
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(frame)
cap.release()

n = len(frames)
pick_idx = np.linspace(0, n - 1, 6).astype(int)

annotated = []
with mp_holistic.Holistic(static_image_mode=True) as holistic:
    for i in pick_idx:
        frame = frames[i]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        annotated_frame = frame.copy()
        mp_drawing.draw_landmarks(
            annotated_frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
        )
        mp_drawing.draw_landmarks(
            annotated_frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
        )
        mp_drawing.draw_landmarks(
            annotated_frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
        )
        annotated.append(cv2.resize(annotated_frame, (320, 240)))

top = np.hstack(annotated[:3])
bottom = np.hstack(annotated[3:])
grid = np.vstack([top, bottom])

cv2.imwrite(OUT_PATH, grid)
print("Guardado en", OUT_PATH, "| video usado:", VIDEO_PATH)
