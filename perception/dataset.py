# dataset.py
import csv
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import json

class TrafficSignDataset(Dataset):
    def __init__(self, processed_root, split='train', img_size=64, normalize=True):
        self.processed_root = Path(processed_root)
        manifest = self.processed_root / "dataset_manifest.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest}. Run preprocess first.")
        
        rows = []
        with open(manifest, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r['split'] == split:
                    rows.append((r['path'], int(r['label'])))
        self.rows = rows

        classes = json.load(open(self.processed_root / "classes.json"))
        self.num_classes = len(classes)
        self.img_size = img_size

        transforms = [
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ]
        if normalize:
            transforms.append(T.Normalize(mean=[0.485,0.456,0.406],
                                          std=[0.229,0.224,0.225]))
        self.transform = T.Compose(transforms)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label
