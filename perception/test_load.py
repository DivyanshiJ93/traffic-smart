# test_load.py
from perception.dataset import TrafficSignDataset
from torch.utils.data import DataLoader

if __name__ == "__main__":
    root = "D:/traffic-smart/data/processed"
    ds = TrafficSignDataset(root, split='train', img_size=64)
    print("Train dataset size:", len(ds))

    dl = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
    batch = next(iter(dl))

    imgs, labels = batch
    print("Batch shapes:", imgs.shape, labels.shape)

    import csv
    with open(root + "/dataset_manifest.csv", newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        cnt = 0
        for r in reader:
            if r['split'] == 'train':
                print("Sample:", r['path'], "label:", r['label'])
                cnt += 1
                if cnt >= 3:
                    break
