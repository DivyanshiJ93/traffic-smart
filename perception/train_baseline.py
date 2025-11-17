# train_baseline.py
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from perception.dataset import TrafficSignDataset
#from models_baseline import SimpleCNN
from perception.models_baseline import SimpleCNN

import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def train(model, train_loader, val_loader, device, epochs=10, lr=1e-3, out_dir="D:/traffic-smart/results/perception"):
    os.makedirs(out_dir, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": []
    }

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        y_true, y_pred = [], []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            y_true += yb.cpu().tolist()
            y_pred += out.argmax(1).cpu().tolist()

        train_loss = float(np.mean(epoch_losses)) if len(epoch_losses) > 0 else 0.0
        train_acc = float(accuracy_score(y_true, y_pred)) if len(y_true) > 0 else 0.0

        # Validation
        model.eval()
        val_losses = []
        y_true_val, y_pred_val = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                loss = loss_fn(out, yb)
                val_losses.append(loss.item())
                y_true_val += yb.cpu().tolist()
                y_pred_val += out.argmax(1).cpu().tolist()

        val_loss = float(np.mean(val_losses)) if len(val_losses) > 0 else 0.0
        val_acc = float(accuracy_score(y_true_val, y_pred_val)) if len(y_true_val) > 0 else 0.0

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "baseline_best.pth"))
            print(f"Saved new best model with val_acc={best_acc:.4f}")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch}/{epochs} | Train Loss={train_loss:.4f} Acc={train_acc:.4f} | Val Loss={val_loss:.4f} Acc={val_acc:.4f}")

    # Plot curves
    try:
        plt.figure()
        plt.plot(history["train_loss"], label="train_loss")
        plt.plot(history["val_loss"], label="val_loss")
        plt.xlabel("epoch")
        plt.legend()
        plt.savefig(os.path.join(out_dir, "loss_curve.png"))
        plt.close()

        plt.figure()
        plt.plot(history["train_acc"], label="train_acc")
        plt.plot(history["val_acc"], label="val_acc")
        plt.xlabel("epoch")
        plt.legend()
        plt.savefig(os.path.join(out_dir, "acc_curve.png"))
        plt.close()
    except Exception as e:
        print("Warning: plotting failed:", e)

    print(f"Training complete. Best Val Acc = {best_acc:.4f}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    root = "D:/traffic-smart/data/processed"
    train_ds = TrafficSignDataset(root, split="train", img_size=64)
    val_ds = TrafficSignDataset(root, split="val", img_size=64)

    print("Train size:", len(train_ds), "Val size:", len(val_ds))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, num_workers=0)

    model = SimpleCNN(num_classes=train_ds.num_classes).to(device)
    train(model, train_loader, val_loader, device, epochs=10, lr=1e-3)

if __name__ == "__main__":
    main()
