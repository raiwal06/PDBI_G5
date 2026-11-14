"""
Diagnóstico del modelo LSTM:
  - curvas de entrenamiento (loss / val_acc) de un fold de ejemplo
  - matriz de confusión agregada con validación cruzada (k-fold)
  - reporte de precisión/recall/f1 por clase

Guarda las imágenes en /home/marco/lsp_project/eval/
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

KEYPOINTS_DIR = "/home/marco/lsp_project/keypoints"
EVAL_DIR = "/home/marco/lsp_project/eval"
os.makedirs(EVAL_DIR, exist_ok=True)

SEQ_LEN = 30
N_FEATURES = 162
EPOCHS = 100
BATCH_SIZE = 8
LR = 1e-3
K_FOLDS = 5

device = torch.device("cpu")


def load_dataset():
    X, y = [], []
    classes = sorted(
        d for d in os.listdir(KEYPOINTS_DIR) if os.path.isdir(os.path.join(KEYPOINTS_DIR, d))
    )
    class_to_idx = {c: i for i, c in enumerate(classes)}
    for c in classes:
        folder = os.path.join(KEYPOINTS_DIR, c)
        for f in os.listdir(folder):
            if f.endswith(".npy"):
                X.append(np.load(os.path.join(folder, f)))
                y.append(class_to_idx[c])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), classes


class SignDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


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


def train_one_fold(X_train, y_train, X_val, y_val, n_classes, track_history=False):
    model = SignLSTM(N_FEATURES, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(SignDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignDataset(X_val, y_val), batch_size=BATCH_SIZE)

    history = {"loss": [], "val_acc": []}

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        total_loss /= len(X_train)

        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
        val_acc = correct / len(X_val)

        if track_history:
            history["loss"].append(total_loss)
            history["val_acc"].append(val_acc)

    # predicciones finales del fold
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_val)).argmax(dim=1).numpy()

    return preds, history


def main():
    X, y, classes = load_dataset()
    print(f"Dataset: {len(y)} muestras, clases: {classes}")

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

    all_true, all_pred = [], []
    first_fold_history = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        track = fold == 0
        preds, history = train_one_fold(X_train, y_train, X_val, y_val, len(classes), track_history=track)

        all_true.extend(y_val.tolist())
        all_pred.extend(preds.tolist())

        if track:
            first_fold_history = history

        fold_acc = (preds == y_val).mean()
        print(f"Fold {fold+1}/{K_FOLDS} -> acc: {fold_acc:.3f}")

    overall_acc = (np.array(all_true) == np.array(all_pred)).mean()
    print(f"\nAccuracy global (out-of-fold, {K_FOLDS}-fold CV): {overall_acc:.3f}\n")

    print(classification_report(all_true, all_pred, target_names=classes, digits=2))

    # --- gráfico 1: curvas de entrenamiento del fold 0 ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(first_fold_history["loss"])
    axes[0].set_title("Loss de entrenamiento (fold 1)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")

    axes[1].plot(first_fold_history["val_acc"])
    axes[1].set_title("Accuracy de validación (fold 1)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val_acc")
    axes[1].set_ylim(0, 1.05)

    plt.tight_layout()
    curves_path = os.path.join(EVAL_DIR, "training_curves.png")
    plt.savefig(curves_path, dpi=130)
    plt.close()
    print("Guardado:", curves_path)

    # --- gráfico 2: matriz de confusión agregada (todas las folds) ---
    cm = confusion_matrix(all_true, all_pred, labels=list(range(len(classes))))

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión ({K_FOLDS}-fold CV, acc={overall_acc:.2f})")

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(im)
    plt.tight_layout()
    cm_path = os.path.join(EVAL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=130)
    plt.close()
    print("Guardado:", cm_path)


if __name__ == "__main__":
    main()
