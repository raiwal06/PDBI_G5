"""
Reconocimiento de señas en vivo: cámara -> keypoints (MediaPipe) -> LSTM -> voz (pyttsx3).

Controles:
    q : salir
"""

import os
import json
import time
import queue
import threading
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import pyttsx3
import mediapipe as mp

MODELS_DIR = "/home/marco/lsp_project/models"
SEQ_LEN = 30
N_FEATURES = 162
UPPER_BODY_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]
CONF_THRESHOLD = 0.85
HAND_PRESENCE_MIN = 0.5   # fracción mínima de frames del buffer con alguna mano detectada
SPEAK_COOLDOWN = 2.0      # segundos mínimos entre anuncios del mismo signo

device = torch.device("cpu")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


class SignLSTM(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, hidden, batch_first=True)
        self.lstm2 = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc1 = nn.Linear(hidden, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, n_classes)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, (h_n, _) = self.lstm2(x)
        x = h_n[-1]
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def extract_landmarks(results):
    pose = np.zeros(len(UPPER_BODY_IDX) * 4)
    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        pose = np.array(
            [[lm[i].x, lm[i].y, lm[i].z, lm[i].visibility] for i in UPPER_BODY_IDX]
        ).flatten()

    left_hand = np.zeros(21 * 3)
    has_left = bool(results.left_hand_landmarks)
    if has_left:
        left_hand = np.array(
            [[p.x, p.y, p.z] for p in results.left_hand_landmarks.landmark]
        ).flatten()

    right_hand = np.zeros(21 * 3)
    has_right = bool(results.right_hand_landmarks)
    if has_right:
        right_hand = np.array(
            [[p.x, p.y, p.z] for p in results.right_hand_landmarks.landmark]
        ).flatten()

    vec = np.concatenate([pose, left_hand, right_hand])
    hand_present = has_left or has_right
    return vec, hand_present


def tts_worker(q):
    while True:
        text = q.get()
        if text is None:
            break
        # se crea un motor nuevo por cada frase: reusar uno solo hace que
        # pyttsx3 se cuelgue después del primer anuncio en Linux/espeak
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.say(text)
        engine.runAndWait()
        engine.stop()


def main():
    with open(os.path.join(MODELS_DIR, "classes.json")) as f:
        classes = json.load(f)

    model = SignLSTM(N_FEATURES, len(classes)).to(device)
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lsp_lstm_best.pt"), map_location=device))
    model.eval()
    print("Clases cargadas:", classes)

    speak_q = queue.Queue()
    threading.Thread(target=tts_worker, args=(speak_q,), daemon=True).start()

    window = deque(maxlen=SEQ_LEN)
    hand_flags = deque(maxlen=SEQ_LEN)

    last_spoken = None
    last_spoken_time = 0.0

    cap = cv2.VideoCapture(2)  # Logitech C925e (USB) - misma cámara usada para grabar el dataset
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        print("No se pudo abrir la cámara /dev/video2 (Logitech). Prueba con 0 si la desconectaste.")
        return

    WINDOW_NAME = "LSP - reconocimiento en vivo (q para salir)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 800, 450)

    with mp_holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            vec, hand_present = extract_landmarks(results)
            window.append(vec)
            hand_flags.append(hand_present)

            mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            )
            mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            )

            label_text = "..."
            if len(window) == SEQ_LEN:
                hand_ratio = sum(hand_flags) / len(hand_flags)
                if hand_ratio >= HAND_PRESENCE_MIN:
                    seq = torch.tensor(np.array(window), dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        logits = model(seq)
                        probs = torch.softmax(logits, dim=1)[0]
                        conf, idx = torch.max(probs, dim=0)
                        conf = conf.item()
                        pred_label = classes[idx.item()]

                    label_text = f"{pred_label} ({conf:.2f})"

                    now = time.time()
                    if conf >= CONF_THRESHOLD and (
                        pred_label != last_spoken or now - last_spoken_time > SPEAK_COOLDOWN
                    ):
                        speak_q.put(pred_label.replace("_", " "))
                        last_spoken = pred_label
                        last_spoken_time = now
                else:
                    label_text = "(manos abajo)"

            # voltear primero (efecto espejo), y recién ahí dibujar el texto
            # para que no quede escrito al revés
            display_frame = cv2.flip(frame, 1)
            cv2.rectangle(display_frame, (0, 0), (420, 40), (0, 0, 0), -1)
            cv2.putText(
                display_frame, label_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

            cv2.imshow(WINDOW_NAME, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    speak_q.put(None)


if __name__ == "__main__":
    main()
