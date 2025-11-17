# eval_resnet.py
import os, json
import torch
import numpy as np
from perception.dataset import TrafficSignDataset
from perception.models_resnet import get_resnet18
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_model(path, device, num_classes):
    model = get_resnet18(num_classes=num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def run_eval(model, loader, device):
    ys, preds = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            preds += out.argmax(1).cpu().tolist()
            ys += yb.tolist()
    acc = accuracy_score(ys, preds)
    cm = confusion_matrix(ys, preds)
    return acc, cm, ys, preds

def save_cm(cm, out_path, classes):
    plt.figure(figsize=(10,10))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title("Confusion matrix (test)")
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=90, fontsize=6)
    plt.yticks(ticks, classes, fontsize=6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_root = "D:/traffic-smart/data/processed"
    ds_test = TrafficSignDataset(proc_root, split="test", img_size=64)
    print("Test size:", len(ds_test))
    loader = DataLoader(ds_test, batch_size=32, shuffle=False, num_workers=0)

    # path to warmup best model
    #model_path = "D:/traffic-smart/results/resnet_warmup/resnet_warmup_best.pth"
    model_path = "D:/traffic-smart/results/resnet_finetuned/resnet_finetuned_best.pth"

    assert os.path.exists(model_path), f"Model not found: {model_path}"

    model = load_model(model_path, device, num_classes=ds_test.num_classes)
    acc, cm, ys, preds = run_eval(model, loader, device)
    print(f"Test accuracy: {acc:.4f}")

    out_dir = "D:/traffic-smart/results/resnet_warmup"
    os.makedirs(out_dir, exist_ok=True)
    save_cm(cm, os.path.join(out_dir, "confusion_matrix_test.png"), json.load(open("D:/traffic-smart/data/processed/classes.json")))
    # save classification report
    report = classification_report(ys, preds, output_dict=True)
    import json
    with open(os.path.join(out_dir, "test_classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("Saved confusion matrix & classification report to", out_dir)
