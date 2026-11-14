"""
Extrae keypoints (pose + manos) de cada video del dataset usando MediaPipe Holistic
y los guarda como secuencias .npy de largo fijo, listas para entrenar el LSTM.

Uso:
    python extract_keypoints.py
"""

import os
import cv2
import numpy as np
import mediapipe as mp

DATASET_DIR = "/home/marco/dataset_lsp"
OUTPUT_DIR = "/home/marco/lsp_project/keypoints"
FIXED_FRAMES = 30  # cada secuencia se normaliza a este número de frames

# carpeta de origen (dataset_lsp) -> etiqueta final (keypoints/)
# varias carpetas pueden mapear a la misma etiqueta (se combinan).
GLOSS_MAP = {
    "barriga": "barriga",
    "cabeza": "cabeza",
    "desde ayer": "desde_ayer",
    "desde ayer nuevo": "desde_ayer",
    "dolor correcto": "dolor",
    "pausa": "pausa",
    # "duele": excluida a propósito, esa data se marcó como inválida
    # "diente": excluida por ahora, la carpeta está vacía
}

mp_holistic = mp.solutions.holistic

# solo puntos de pose relevantes para señas: nariz, hombros, codos, muñecas, caderas.
# se excluyen piernas/pies y el detalle facial de pose (ruido sensible al encuadre de la cámara).
UPPER_BODY_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]


def extract_landmarks(results):
    """Convierte los resultados de Holistic en un solo vector plano por frame."""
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

    return np.concatenate([pose, left_hand, right_hand])  # 132 + 63 + 63 = 258


def process_video(video_path, holistic):
    cap = cv2.VideoCapture(video_path)
    frames_kp = []

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)
        frames_kp.append(extract_landmarks(results))

    cap.release()

    if len(frames_kp) == 0:
        return None

    frames_kp = np.array(frames_kp)  # (n_frames, 258)

    # normalizar a FIXED_FRAMES: muestreo uniforme si hay de más, padding si faltan
    n = len(frames_kp)
    if n >= FIXED_FRAMES:
        idx = np.linspace(0, n - 1, FIXED_FRAMES).astype(int)
        seq = frames_kp[idx]
    else:
        pad = np.repeat(frames_kp[-1:], FIXED_FRAMES - n, axis=0)
        seq = np.concatenate([frames_kp, pad], axis=0)

    return seq  # (FIXED_FRAMES, 258)


def main():
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # agrupar carpetas de origen por etiqueta final
    label_to_sources = {}
    for source, label in GLOSS_MAP.items():
        label_to_sources.setdefault(label, []).append(source)

    print(f"Etiquetas a procesar: {sorted(label_to_sources.keys())}\n")

    for label, sources in sorted(label_to_sources.items()):
        out_dir = os.path.join(OUTPUT_DIR, label)
        os.makedirs(out_dir, exist_ok=True)

        counter = 0
        for source in sources:
            in_dir = os.path.join(DATASET_DIR, source)
            if not os.path.isdir(in_dir):
                print(f"  ⚠ carpeta no encontrada, se ignora: {in_dir}")
                continue

            videos = [f for f in os.listdir(in_dir) if f.lower().endswith((".mp4", ".mov", ".avi", ".webm"))]
            print(f"[{label}] <- '{source}': {len(videos)} clips")

            for video_name in videos:
                video_path = os.path.join(in_dir, video_name)
                seq = process_video(video_path, holistic)

                if seq is None:
                    print(f"  ⚠ no se pudo leer: {video_name}")
                    continue

                out_path = os.path.join(out_dir, f"{counter:03d}.npy")
                np.save(out_path, seq)
                counter += 1

        print(f"  -> {counter} secuencias guardadas en {out_dir}\n")

    holistic.close()
    print("Listo. Keypoints guardados en:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
