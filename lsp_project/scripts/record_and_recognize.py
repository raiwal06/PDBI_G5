"""
Reconocimiento por confirmación manual: el modelo mira continuamente la cámara
y muestra en vivo qué seña cree que estás haciendo. Cuando estés haciendo la
seña que quieres, presiona CONFIRMAR (o ESPACIO) para agregarla a la frase.
Cuando termines todas las señas, presiona DECIR FRASE (o ENTER) para armar y
decir la oración completa.

Controles:
    ESPACIO o clic en CONFIRMAR    : agregar la seña que se está viendo ahora
    ENTER o clic en DECIR FRASE    : armar y decir la frase, limpiar la lista
    q                              : salir
"""

import os
import json
import time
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
CONF_THRESHOLD = 0.70
FLASH_SECONDS = 0.7
PROCESS_SCALE = 0.5  # factor de reescalado del frame antes de MediaPipe (misma relación de aspecto)
NON_WORD_LABELS = {"pausa"}  # clases del modelo que no son una palabra real de la frase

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
        x = self.relu(self.fc1(h_n[-1]))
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
    if results.left_hand_landmarks:
        left_hand = np.array(
            [[p.x, p.y, p.z] for p in results.left_hand_landmarks.landmark]
        ).flatten()

    right_hand = np.zeros(21 * 3)
    if results.right_hand_landmarks:
        right_hand = np.array(
            [[p.x, p.y, p.z] for p in results.right_hand_landmarks.landmark]
        ).flatten()

    return np.concatenate([pose, left_hand, right_hand])


def resample(seq, target_len=SEQ_LEN):
    n = len(seq)
    if n == 0:
        return np.zeros((target_len, N_FEATURES))
    if n >= target_len:
        idx = np.linspace(0, n - 1, target_len).astype(int)
        return np.array(seq)[idx]
    seq = np.array(seq)
    pad = np.repeat(seq[-1:], target_len - n, axis=0)
    return np.concatenate([seq, pad], axis=0)


def classify(seq, model, classes):
    x = torch.tensor(resample(seq), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    return classes[idx.item()], conf.item()


def compose_sentence(glosas):
    g = set(glosas)
    if g == {"desde_ayer", "dolor", "cabeza"}:
        return "desde ayer tengo dolor de cabeza"
    if g == {"desde_ayer", "dolor", "barriga"}:
        return "desde ayer tengo dolor de barriga"
    if g == {"desde_ayer", "dolor", "diente"}:
        return "desde ayer tengo dolor de diente"
    if g == {"dolor", "cabeza"}:
        return "dolor de cabeza"
    if g == {"dolor", "barriga"}:
        return "dolor de barriga"
    if g == {"dolor", "diente"}:
        return "dolor de diente"
    if g == {"desde_ayer", "dolor"}:
        return "desde ayer tengo dolor"
    if g == {"desde_ayer"}:
        return "desde ayer"
    if g == {"dolor"}:
        return "dolor"
    if g == {"cabeza"}:
        return "cabeza"
    if g == {"barriga"}:
        return "barriga"
    if g == {"diente"}:
        return "diente"
    if not g:
        return None
    return " ".join(w.replace("_", " ") for w in glosas)


TTS_VOICE = "roa/es-419"  # español latinoamericano (espeak-ng)
TTS_RATE = 120             # palabras por minuto; más bajo = más lento


def speak(text):
    def _run():
        engine = pyttsx3.init()
        engine.setProperty("voice", TTS_VOICE)
        engine.setProperty("rate", TTS_RATE)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    threading.Thread(target=_run, daemon=True).start()


def main():
    with open(os.path.join(MODELS_DIR, "classes.json")) as f:
        classes = json.load(f)

    model = SignLSTM(N_FEATURES, len(classes)).to(device)
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "lsp_lstm_best.pt"), map_location=device))
    model.eval()
    print("Clases cargadas:", classes)

    cap = cv2.VideoCapture(2)  # Logitech C925e (USB) - misma cámara usada para grabar el dataset
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        print("No se pudo abrir la cámara /dev/video2 (Logitech). Prueba con 0 si la desconectaste.")
        return

    PANEL_WIDTH = 330
    BTN_CONFIRM_TL = (20, 20)
    BTN_CONFIRM_BR = (230, 70)
    BTN_SAY_TL = (20, 85)
    BTN_SAY_BR = (230, 135)

    WINDOW_NAME = "LSP - reconocimiento (ESPACIO confirma, ENTER dice la frase, q sale)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1080, 450)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * PROCESS_SCALE)

    state = {
        "live_window": deque(maxlen=SEQ_LEN),
        "live_label": None,
        "live_conf": 0.0,
        "glosas": [],
        "cuts_log": [],
        "result_text": "Haz una seña y presiona CONFIRMAR",
        "flash_until": 0.0,
        "flash_text": "",
        "flash_color": (0, 255, 0),
    }

    def flash(text, color):
        state["flash_text"] = text
        state["flash_color"] = color
        state["flash_until"] = time.time() + FLASH_SECONDS

    def confirm_sign():
        label, conf = state["live_label"], state["live_conf"]
        if label is None:
            flash("todavía viendo...", (0, 165, 255))
            return
        if label in NON_WORD_LABELS:
            flash("esa no es una palabra", (0, 165, 255))
            return
        if conf < CONF_THRESHOLD:
            flash(f"no seguro: {label}?", (0, 165, 255))
            return
        state["glosas"].append(label)
        state["cuts_log"].append(f"{len(state['glosas'])}. {label} ({conf:.2f})")
        state["result_text"] = f"Frase hasta ahora: {state['glosas']}"
        flash(f"OK: {label}", (0, 220, 0))
        print(f"Confirmado: {label} ({conf:.2f}) -> {state['glosas']}")

    def say_sentence():
        glosas = state["glosas"]
        if not glosas:
            flash("no hay nada que decir", (0, 165, 255))
            return
        frase = compose_sentence(glosas)
        state["result_text"] = f"{glosas} -> \"{frase}\""
        print("Frase final:", frase)
        speak(frase)
        flash(f"\"{frase}\"", (0, 220, 0))
        state["glosas"] = []
        state["cuts_log"] = []

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        bx, by = x - frame_w, y
        if BTN_CONFIRM_TL[0] <= bx <= BTN_CONFIRM_BR[0] and BTN_CONFIRM_TL[1] <= by <= BTN_CONFIRM_BR[1]:
            confirm_sign()
        elif BTN_SAY_TL[0] <= bx <= BTN_SAY_BR[0] and BTN_SAY_TL[1] <= by <= BTN_SAY_BR[1]:
            say_sentence()

    # con el backend Qt, la ventana recién existe de verdad tras el primer
    # imshow; hay que forzarlo antes de poder registrar el mouse callback
    cv2.imshow(WINDOW_NAME, np.zeros((100, 100, 3), dtype=np.uint8))
    cv2.waitKey(200)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    with mp_holistic.Holistic(
        model_complexity=0,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.resize(frame, None, fx=PROCESS_SCALE, fy=PROCESS_SCALE)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            vec = extract_landmarks(results)

            state["live_window"].append(vec)
            if len(state["live_window"]) == SEQ_LEN:
                state["live_label"], state["live_conf"] = classify(list(state["live_window"]), model, classes)

            mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            )
            mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            )

            display_frame = cv2.flip(frame, 1)

            live_text = (
                f"Viendo: {state['live_label']} ({state['live_conf']:.2f})"
                if state["live_label"] else "Viendo: ..."
            )
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(display_frame, live_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.rectangle(display_frame, (0, display_frame.shape[0] - 40), (display_frame.shape[1], display_frame.shape[0]), (0, 0, 0), -1)
            cv2.putText(display_frame, state["result_text"], (10, display_frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if time.time() < state["flash_until"]:
                h, w = display_frame.shape[:2]
                cv2.rectangle(display_frame, (0, 0), (w - 1, h - 1), state["flash_color"], 10)
                text = state["flash_text"]
                tsize = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
                tx = max(10, (w - tsize[0]) // 2)
                ty = h // 2
                cv2.rectangle(display_frame, (tx - 15, ty - tsize[1] - 15), (tx + tsize[0] + 15, ty + 15), (0, 0, 0), -1)
                cv2.putText(display_frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.1, state["flash_color"], 3)

            # --- panel lateral: 2 botones + detección en vivo + lista ---
            panel = np.full((display_frame.shape[0], PANEL_WIDTH, 3), 40, dtype=np.uint8)

            cv2.rectangle(panel, BTN_CONFIRM_TL, BTN_CONFIRM_BR, (0, 160, 0), -1)
            cv2.putText(panel, "CONFIRMAR", (35, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.rectangle(panel, BTN_SAY_TL, BTN_SAY_BR, (160, 90, 0), -1)
            cv2.putText(panel, "DECIR FRASE", (30, 117), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.putText(panel, "Cortes:", (15, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            for i, line in enumerate(state["cuts_log"][-8:]):
                cv2.putText(panel, line, (15, 205 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            canvas = np.hstack([display_frame, panel])
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord(" "):
                confirm_sign()
            if key in (13, 10):  # ENTER
                say_sentence()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
