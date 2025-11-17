"""
preprocess.py

Usage examples:
python preprocess.py --src "D:/traffic-smart/data/raw/GTSRB/Final_Training/Images" --dst "D:/traffic-smart/data/processed" --img-size 64
python preprocess.py --src "D:/traffic-smart/data/raw/Train" --dst "D:/traffic-smart/data/processed" --img-size 64 --subset 50

This script:
- Finds images under --src (recursively)
- Uses parent folder name as class label (Train/<class_id>/img)
- Optionally limits per-class images with --subset for debug
- Performs resize + simple augmentation for train split
- Produces processed images under dst/{train,val,test}/{class}/
- Writes dataset_manifest.csv with columns: path,label,split
- Writes classes.json with ordered list of class names
"""
import os
import argparse
from pathlib import Path
from PIL import Image, ImageEnhance
import random
import csv
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import json

random.seed(42)

AUG_ROT = 12  # degrees
AUG_TRANS = 4  # pixels
AUG_BRIGHTNESS = 0.15

def list_images(src_folder):
    exts = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp'}
    for root, _, files in os.walk(src_folder):
        for f in files:
            if Path(f).suffix.lower() in exts:
                yield os.path.join(root, f)

def center_crop_square(pil_img):
    w,h = pil_img.size
    minside = min(w,h)
    left = (w-minside)//2
    top = (h-minside)//2
    return pil_img.crop((left, top, left+minside, top+minside))

def augment_image(img):
    # Random rotation
    if random.random() < 0.6:
        ang = random.uniform(-AUG_ROT, AUG_ROT)
        img = img.rotate(ang, resample=Image.BILINEAR)
    # brightness jitter
    if random.random() < 0.5:
        enhancer = ImageEnhance.Brightness(img)
        factor = 1.0 + random.uniform(-AUG_BRIGHTNESS, AUG_BRIGHTNESS)
        img = enhancer.enhance(factor)
    # small translation via affine
    if random.random() < 0.4:
        tx = random.uniform(-AUG_TRANS, AUG_TRANS)
        ty = random.uniform(-AUG_TRANS, AUG_TRANS)
        img = img.transform(img.size, Image.AFFINE, (1,0,tx,0,1,ty))
    return img

def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)

def process_image(in_path, out_path, img_size, do_augment=False):
    try:
        img = Image.open(in_path).convert('RGB')
    except Exception as e:
        print(f"Could not open {in_path}: {e}")
        return False
    img = center_crop_square(img)
    img = img.resize((img_size, img_size), Image.BILINEAR)
    if do_augment:
        img = augment_image(img)
    safe_mkdir(os.path.dirname(out_path))
    img.save(out_path)
    return True

def infer_label_from_path(p):
    # assume parent folder name is label (e.g., Train/00000/img.ppm)
    return Path(p).parent.name

def main(args):
    src = Path(args.src)
    dst = Path(args.dst)
    img_size = args.img_size
    val_split = args.val_split
    test_split = args.test_split
    subset = args.subset

    if not src.exists():
        raise SystemExit(f"Source path does not exist: {src}")

    all_imgs = list(list_images(src))
    if len(all_imgs) == 0:
        raise SystemExit(f"No images found under {src}")

    # Build (path,label) list
    data = []
    for p in all_imgs:
        label = infer_label_from_path(p)
        data.append((p, label))

    # Optionally take subset per class for quick debug
    if subset and subset > 0:
        print(f"Limiting to subset={subset} per class")
        by_class = {}
        for p,l in data:
            by_class.setdefault(l, []).append(p)
        new_data = []
        for l, items in by_class.items():
            random.shuffle(items)
            new_data += [(x,l) for x in items[:subset]]
        data = new_data

    labels = sorted(list({l for _,l in data}))
    label2idx = {l:i for i,l in enumerate(labels)}
    print(f"Found {len(labels)} classes.")

    # Prepare stratified split
    paths = [p for p,_ in data]
    y = [label2idx[l] for _,l in data]
    if val_split + test_split > 0:
        train_paths, temp_paths, train_y, temp_y = train_test_split(paths, y, test_size=(val_split+test_split), stratify=y, random_state=42)
        rel = 0.0
        if (val_split + test_split) > 0:
            rel = val_split / (val_split + test_split)
        val_paths, test_paths, val_y, test_y = train_test_split(temp_paths, temp_y, test_size=(1-rel), stratify=temp_y, random_state=42)
    else:
        train_paths, val_paths, test_paths = paths, [], []
        train_y = y
        val_y = []
        test_y = []

    splits = {
        'train': (train_paths, train_y),
        'val': (val_paths, val_y),
        'test': (test_paths, test_y)
    }

    manifest_rows = []
    print("Processing and saving images...")
    for split_name, (plist, ylist) in splits.items():
        for i, (p,label_idx) in enumerate(zip(plist, ylist)):
            label_name = labels[label_idx]
            out_dir = dst / split_name / label_name
            safe_mkdir(out_dir)
            base = Path(p).stem
            out_path = out_dir / f"{base}.png"
            do_aug = (split_name == 'train')
            ok = process_image(p, str(out_path), img_size, do_augment=do_aug)
            if ok:
                manifest_rows.append([str(out_path), label_idx, split_name])

    # Save manifest and classes
    safe_mkdir(dst)
    manifest_fp = dst / "dataset_manifest.csv"
    with open(manifest_fp, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path','label','split'])
        writer.writerows(manifest_rows)

    with open(dst / "classes.json", "w", encoding='utf-8') as f:
        json.dump(labels, f, indent=2)

    print("Done. Processed data at:", dst)
    print("Manifest:", manifest_fp)
    print("Classes saved to:", dst / "classes.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Raw dataset root (folder with class subfolders)")
    parser.add_argument("--dst", required=True, help="Processed output root")
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--subset", type=int, default=0, help="If >0, limit per-class images (for debug)")
    args = parser.parse_args()
    main(args)
