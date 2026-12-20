
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# Provided baseline, compared with ActionCNN1D below.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN1D(nn.Module):
    """
    1D CNN over time: each frame's values are channels, convolution slides along the 30 frames,
    so the same short movement pattern is recognized wherever it occurs in the window.
    """
    def __init__(self, frame_dim, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(frame_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):                 # x: (batch, frames, frame_dim)
        return self.network(x.transpose(1, 2))


MODEL_TYPE = "cnn"   # "mlp" (baseline) | "cnn"  -> model comparison experiment
CLASS_WEIGHTS = True # class-imbalance fix: classes with fewer training windows weigh more in the loss
# final model only; the MLP baseline is trained as provided
ROTATE = MODEL_TYPE == "cnn"             # turn every training window by a random angle (side views)
MAX_ANGLE = 60   # degrees. A full 360 turn erases forward (charleston kick) vs sideways (hiphop two-step)
MEMBERS = 5 if MODEL_TYPE == "cnn" else 1  # train this many models (different seeds) and average them
SEED = 42


def rotate_yaw(x):
    """
    Data augmentation: turn each window of a batch about the vertical (y) axis by its own random angle
    (up to MAX_ANGLE to either side), as if the dancer had been filmed from another direction.
    x: (batch, frames, values), values = x, y, z of each joint position / velocity
    """
    angle = (torch.rand(len(x), 1, 1, device=x.device) * 2 - 1) * MAX_ANGLE * torch.pi / 180
    c, s = torch.cos(angle), torch.sin(angle)
    v = x.reshape(*x.shape[:2], -1, 3)
    out = torch.stack([c * v[..., 0] - s * v[..., 2], v[..., 1], s * v[..., 0] + c * v[..., 2]], dim=-1)
    return out.reshape(x.shape)


class Ensemble(nn.Module):
    """Averages the softmax probabilities of its members. Returns log-probabilities,
    so softmax(output) is the average and the model is used like a single one."""
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        probs = torch.stack([torch.softmax(m(x), dim=1) for m in self.members])
        return torch.log(probs.mean(dim=0).clamp(min=1e-12))


def class_weights(y, num_classes):
    """weight_c = N / (C * count_c)  (all 1 when classes are balanced)"""
    counts = torch.bincount(torch.as_tensor(y), minlength=num_classes).float().clamp(min=1)
    return counts.sum() / (num_classes * counts)


def build_model(model_type, seq_shape, num_classes, members=1):
    """seq_shape = (frames, frame_dim). Used here, in p4_predict.py and in p6_make_demo.py."""
    if members > 1:
        return Ensemble([build_model(model_type, seq_shape, num_classes) for _ in range(members)])
    if model_type == "mlp":
        return ActionMLP(input_size=int(np.prod(seq_shape)), num_classes=num_classes)
    if model_type == "cnn":
        return ActionCNN1D(frame_dim=seq_shape[1], num_classes=num_classes)
    raise ValueError(f"Unknown model type: {model_type}")


def evaluate(model, loader, criterion, device):
    """-> (mean loss, accuracy)"""
    model.eval()
    loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return loss / n, correct / n


def train_one(seed, train_dataset, val_loader, seq_shape, num_classes, weight, device):
    """Train one model; return it with the weights of its best validation epoch."""
    torch.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        drop_last=True   # a last batch of 1 sample would crash BatchNorm in the CNN
    )
    model = build_model(MODEL_TYPE, seq_shape, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_acc, best_state = -1.0, None

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            if ROTATE:
                X = rotate_yaw(X)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss / len(train_dataset):.4f} | "
            f"Train Acc: {train_correct / len(train_dataset):.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load dataset
    def load(split):
        X = np.load(DATA_DIR / f"X_{split}.npy")
        y = np.load(DATA_DIR / f"y_{split}.npy")
        return TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))

    train_dataset, val_dataset = load("train"), load("val")
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    X_train, y_train = train_dataset.tensors
    seq_shape = tuple(X_train.shape[1:])   # 30 frames x 60 values

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        num_classes = len(json.load(f))
    print(f"Model: {MODEL_TYPE} x {MEMBERS} | rotation: {ROTATE} | input: {seq_shape} | classes: {num_classes}")

    weight = class_weights(y_train, num_classes).to(device) if CLASS_WEIGHTS else None
    if weight is not None:
        print("Class weights:", [round(w, 2) for w in weight.tolist()])

    models = []
    for i in range(MEMBERS):
        print(f"\n--- model {i + 1}/{MEMBERS} (seed {SEED + i}) ---")
        models.append(train_one(SEED + i, train_dataset, val_loader, seq_shape, num_classes, weight, device))
    model = Ensemble(models) if MEMBERS > 1 else models[0]

    model_path = MODEL_DIR / f"best_{MODEL_TYPE}.pth"
    torch.save(model.state_dict(), model_path)
    # tells p4_predict.py and p6_make_demo.py which model to rebuild
    with open(MODEL_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump({"model_type": MODEL_TYPE, "members": MEMBERS, "checkpoint": model_path.name,
                   "seq_shape": list(seq_shape)}, f, indent=2)

    _, val_acc = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
    print(f"\nTraining completed. Validation accuracy of the saved model: {val_acc:.3f}")


if __name__ == "__main__":
    main()
