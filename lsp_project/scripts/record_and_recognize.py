"""
Reconocimiento por confirmación manual, con dos frases/modelos independientes.
El modelo mira continuamente la cámara y muestra en vivo qué seña cree que
estás haciendo. Cuando estés haciendo la seña que quieres, presiona CONFIRMAR
(o ESPACIO) para agregarla a la frase. Cuando termines todas las señas,
presiona DECIR FRASE (o ENTER) para armar y decir la oración completa.

Los botones FRASE 1 / FRASE 2 cambian qué modelo está activo (son dos
entrenamientos completamente separados, no se mezclan entre sí).

Controles:
    1 o clic en FRASE 1            : usar el modelo de "desde ayer tengo dolor..."
    2 o clic en FRASE 2            : usar el modelo de "me siento muy cansado..."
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

SEQ_LEN = 30
N_FEATURES = 162
UPPER_BODY_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]
CONF_THRESHOLD = 0.88
FLASH_SECONDS = 0.7
PROCESS_EVERY_N = 2  # procesar 1 de cada N frames con MediaPipe (subir si la Raspberry va lenta)
CAMERA_INDEX = 2  # Logitech C925e: índice 2 en la laptop, probablemente 0 en la Raspberry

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


# --- FRASE 1: "desde ayer tengo dolor de cabeza / barriga / diente" ---
def compose_sentence_frase1(glosas):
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


# --- FRASE 2: "me siento muy cansado y no puedo dormir" ---
FRASE2_TEXT = {
    "yo_sentir": "me siento",
    "muy_cansado": "muy cansado",
    "no_poder": "no puedo",
    "dormir": "dormir",
}


def compose_sentence_frase2(glosas):
    g = set(glosas)
    if g == {"yo_sentir", "muy_cansado", "no_poder", "dormir"}:
        return "me siento muy cansado y no puedo dormir"
    if g == {"yo_sentir", "muy_cansado"}:
        return "me siento muy cansado"
    if g == {"no_poder", "dormir"}:
        return "no puedo dormir"
    if g == {"yo_sentir"}:
        return "me siento"
    if g == {"muy_cansado"}:
        return "muy cansado"
    if g == {"no_poder"}:
        return "no puedo"
    if g == {"dormir"}:
        return "dormir"
    if not g:
        return None
    return " ".join(FRASE2_TEXT.get(w, w) for w in glosas)


# rutas relativas a dónde vive este script (scripts/.. = raíz de lsp_project),
# así funciona igual sin importar en qué carpeta/máquina esté el proyecto
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# modos disponibles: cada uno con su propia carpeta de modelo, clases a
# ignorar como "palabra" y función para armar la frase final
MODES = {
    1: {
        "label": "FRASE 1",
        "models_dir": os.path.join(PROJECT_DIR, "models"),
        "non_words": {"pausa"},
        "compose": compose_sentence_frase1,
        "hint": "ej: desde ayer tengo dolor de cabeza",
    },
    2: {
        "label": "FRASE 2",
        "models_dir": os.path.join(PROJECT_DIR, "models_frase2"),
        "non_words": set(),
        "compose": compose_sentence_frase2,
        "hint": "ej: me siento muy cansado y no puedo dormir",
    },
}


def load_mode(mode_id):
    cfg = MODES[mode_id]
    with open(os.path.join(cfg["models_dir"], "classes.json")) as f:
        classes = json.load(f)
    model = SignLSTM(N_FEATURES, len(classes)).to(device)
    model.load_state_dict(
        torch.load(os.path.join(cfg["models_dir"], "lsp_lstm_best.pt"), map_location=device)
    )
    model.eval()
    return model, classes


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
    models = {mid: load_mode(mid) for mid in MODES}
    for mid, (_, classes) in models.items():
        print(f"[{MODES[mid]['label']}] clases:", classes)

    cap = cv2.VideoCapture(CAMERA_INDEX)  # Logitech C925e (USB) - misma cámara usada para grabar el dataset
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara en el índice {CAMERA_INDEX}. Revisa CAMERA_INDEX al inicio del script.")
        return

    PANEL_WIDTH = 330
    BTN_MODE1_TL, BTN_MODE1_BR = (20, 20), (155, 60)
    BTN_MODE2_TL, BTN_MODE2_BR = (175, 20), (310, 60)
    BTN_CONFIRM_TL, BTN_CONFIRM_BR = (20, 75), (230, 125)
    BTN_SAY_TL, BTN_SAY_BR = (20, 140), (230, 190)

    WINDOW_NAME = "LSP - reconocimiento (1/2 cambia frase, ESPACIO confirma, ENTER dice, q sale)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1080, 450)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    state = {
        "mode": 1,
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

    def set_mode(mode_id):
        if state["mode"] == mode_id:
            return
        state["mode"] = mode_id
        state["live_window"].clear()
        state["live_label"] = None
        state["live_conf"] = 0.0
        state["glosas"] = []
        state["cuts_log"] = []
        state["result_text"] = f"{MODES[mode_id]['label']} activa — {MODES[mode_id]['hint']}"
        flash(MODES[mode_id]["label"], (255, 200, 0))

    def confirm_sign():
        cfg = MODES[state["mode"]]
        label, conf = state["live_label"], state["live_conf"]
        if label is None:
            flash("todavía viendo...", (0, 165, 255))
            return
        if label in cfg["non_words"]:
            flash("esa no es una palabra", (0, 165, 255))
            return
        if conf < CONF_THRESHOLD:
            flash(f"no seguro: {label}?", (0, 165, 255))
            return
        state["glosas"].append(label)
        state["cuts_log"].append(f"{len(state['glosas'])}. {label} ({conf:.2f})")
        state["result_text"] = f"Frase hasta ahora: {state['glosas']}"
        flash(f"OK: {label}", (0, 220, 0))
        print(f"[{cfg['label']}] Confirmado: {label} ({conf:.2f}) -> {state['glosas']}")

    def say_sentence():
        cfg = MODES[state["mode"]]
        glosas = state["glosas"]
        if not glosas:
            flash("no hay nada que decir", (0, 165, 255))
            return
        frase = cfg["compose"](glosas)
        state["result_text"] = f"{glosas} -> \"{frase}\""
        print(f"[{cfg['label']}] Frase final:", frase)
        speak(frase)
        flash(f"\"{frase}\"", (0, 220, 0))
        state["glosas"] = []
        state["cuts_log"] = []

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        bx, by = x - frame_w, y
        if BTN_MODE1_TL[0] <= bx <= BTN_MODE1_BR[0] and BTN_MODE1_TL[1] <= by <= BTN_MODE1_BR[1]:
            set_mode(1)
        elif BTN_MODE2_TL[0] <= bx <= BTN_MODE2_BR[0] and BTN_MODE2_TL[1] <= by <= BTN_MODE2_BR[1]:
            set_mode(2)
        elif BTN_CONFIRM_TL[0] <= bx <= BTN_CONFIRM_BR[0] and BTN_CONFIRM_TL[1] <= by <= BTN_CONFIRM_BR[1]:
            confirm_sign()
        elif BTN_SAY_TL[0] <= bx <= BTN_SAY_BR[0] and BTN_SAY_TL[1] <= by <= BTN_SAY_BR[1]:
            say_sentence()

    # con el backend Qt, la ventana recién existe de verdad tras el primer
    # imshow; hay que forzarlo antes de poder registrar el mouse callback
    cv2.imshow(WINDOW_NAME, np.zeros((100, 100, 3), dtype=np.uint8))
    cv2.waitKey(200)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    frame_count = 0
    last_results = None

    with mp_holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # sin reescalar ni bajar la complejidad del modelo de pose: tiene que
            # coincidir exactamente con cómo extract_keypoints.py generó el dataset
            # (resolución completa, model_complexity por defecto), si no los keypoints
            # salen sistemáticamente distintos y el modelo queda "seguro" pero mal.
            #
            # en vez de eso, en máquinas lentas (Raspberry) procesamos solo 1 de
            # cada PROCESS_EVERY_N frames capturados; los demás se muestran tal
            # cual, sin pasar por MediaPipe, para no perder fluidez de video.
            frame_count += 1
            if frame_count % PROCESS_EVERY_N == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)
                last_results = results
                vec = extract_landmarks(results)

                model, classes = models[state["mode"]]
                state["live_window"].append(vec)
                if len(state["live_window"]) == SEQ_LEN:
                    state["live_label"], state["live_conf"] = classify(list(state["live_window"]), model, classes)

            if last_results is not None:
                mp_drawing.draw_landmarks(
                    frame, last_results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
                )
                mp_drawing.draw_landmarks(
                    frame, last_results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
                )

            display_frame = cv2.flip(frame, 1)

            live_text = (
                f"[{MODES[state['mode']]['label']}] Viendo: {state['live_label']} ({state['live_conf']:.2f})"
                if state["live_label"] else f"[{MODES[state['mode']]['label']}] Viendo: ..."
            )
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(display_frame, live_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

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

            # --- panel lateral: selector de frase + 2 botones + detección + lista ---
            panel = np.full((display_frame.shape[0], PANEL_WIDTH, 3), 40, dtype=np.uint8)

            mode1_color = (0, 140, 200) if state["mode"] == 1 else (70, 70, 70)
            mode2_color = (0, 140, 200) if state["mode"] == 2 else (70, 70, 70)
            cv2.rectangle(panel, BTN_MODE1_TL, BTN_MODE1_BR, mode1_color, -1)
            cv2.putText(panel, "FRASE 1", (45, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.rectangle(panel, BTN_MODE2_TL, BTN_MODE2_BR, mode2_color, -1)
            cv2.putText(panel, "FRASE 2", (200, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.rectangle(panel, BTN_CONFIRM_TL, BTN_CONFIRM_BR, (0, 160, 0), -1)
            cv2.putText(panel, "CONFIRMAR", (35, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.rectangle(panel, BTN_SAY_TL, BTN_SAY_BR, (160, 90, 0), -1)
            cv2.putText(panel, "DECIR FRASE", (30, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.putText(panel, "Cortes:", (15, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            for i, line in enumerate(state["cuts_log"][-7:]):
                cv2.putText(panel, line, (15, 255 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            canvas = np.hstack([display_frame, panel])
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord(" "):
                confirm_sign()
            if key in (13, 10):  # ENTER
                say_sentence()
            if key == ord("1"):
                set_mode(1)
            if key == ord("2"):
                set_mode(2)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
