"""
Entrena un LSTM para clasificar glosas de lengua de señas a partir de los
keypoints extraídos (keypoints/<glosa>/*.npy, shape (30, 258)).

Uso:
    python train_lstm.py
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

KEYPOINTS_DIR = "/home/marco/lsp_project/keypoints"
MODELS_DIR = "/home/marco/lsp_project/models"
os.makedirs(MODELS_DIR, exist_ok=True)

SEQ_LEN = 30
N_FEATURES = 162
EPOCHS = 150
BATCH_SIZE = 8
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
                seq = np.load(os.path.join(folder, f))
                X.append(seq)
                y.append(class_to_idx[c])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    return X, y, classes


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
        x = h_n[-1]  # último estado oculto
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def main():
    X, y, classes = load_dataset()
    print(f"Dataset: {X.shape[0]} secuencias, {len(classes)} clases -> {classes}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")

    train_loader = DataLoader(SignDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SignDataset(X_val, y_val), batch_size=BATCH_SIZE)

    model = SignLSTM(N_FEATURES, len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(X_train)

        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                pred = out.argmax(dim=1)
                correct += (pred == yb).sum().item()
        val_acc = correct / len(X_val)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "lsp_lstm_best.pt"))

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | loss={train_loss:.4f} | val_acc={val_acc:.3f}")

    print(f"\nMejor val_acc: {best_val_acc:.3f}")
    print(f"Modelo guardado en {MODELS_DIR}/lsp_lstm_best.pt")

    with open(os.path.join(MODELS_DIR, "classes.json"), "w") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    print(f"Clases guardadas en {MODELS_DIR}/classes.json")


if __name__ == "__main__":
    main()
