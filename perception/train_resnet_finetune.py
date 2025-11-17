# train_resnet_finetune.py
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from perception.dataset import TrafficSignDataset
from perception.models_resnet import get_resnet18
import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def train(model, train_loader, val_loader, device, epochs=8, lr=1e-4, out_dir="D:/traffic-smart/results/resnet_finetuned"):
    os.makedirs(out_dir, exist_ok=True)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0
    for epoch in range(1, epochs+1):
        model.train()
        losses, ys, preds = [], [], []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            ys += yb.cpu().tolist()
            preds += out.argmax(1).cpu().tolist()

        train_loss = np.mean(losses)
        train_acc = accuracy_score(ys, preds)

        # Validation
        model.eval()
        losses, ys, preds = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                losses.append(loss_fn(out, yb).item())
                ys += yb.cpu().tolist()
                preds += out.argmax(1).cpu().tolist()

        val_loss = np.mean(losses)
        val_acc = accuracy_score(ys, preds)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"{out_dir}/resnet_finetuned_best.pth")
            print(f"[BEST] epoch {epoch}, val_acc={val_acc:.4f}")

        print(f"Epoch {epoch}/{epochs} | Train {train_loss:.4f}, {train_acc:.4f} | Val {val_loss:.4f}, {val_acc:.4f}")

    print("Fine-tuning complete. Best acc:", best_acc)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    root = "D:/traffic-smart/data/processed"
    train_ds = TrafficSignDataset(root, split="train", img_size=64)
    val_ds = TrafficSignDataset(root, split="val", img_size=64)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8, num_workers=0)

    # load warmup weights and unfreeze layer4
    model = get_resnet18(num_classes=train_ds.num_classes, mode="finetune")
    warmup_path = "D:/traffic-smart/results/resnet_warmup/resnet_warmup_best.pth"
    model.load_state_dict(torch.load(warmup_path, map_location=device), strict=False)
    model.to(device)

    train(model, train_loader, val_loader, device)

if __name__ == "__main__":
    main()
