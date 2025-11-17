import os
import shutil
import random

# Where your processed GTSRB images are stored
SRC_ROOT = r"D:\traffic-smart\data\processed\train"

# Where we want to save sample sign images
DEST_ROOT = r"D:\traffic-smart\rl\sign_samples"

os.makedirs(DEST_ROOT, exist_ok=True)

# Maps class folder → readable sign name
CLASS_MAP = {
    1:  "speed30",
    2:  "speed50",
    3:  "speed60",
    4:  "speed70",
    12: "priority",
    13: "yield",
    14: "stop",
    17: "noentry",
    27: "pedestrian",
    28: "children",
    34: "left",
    35: "ahead",
    36: "right",
    38: "keepleft",
    40: "roundabout"
}

def pick_one_image(class_id):
    class_folder = os.path.join(SRC_ROOT, str(class_id))
    files = [f for f in os.listdir(class_folder) if f.lower().endswith(".png")]
    if not files:
        print(f"[WARN] No PNG files in class {class_id}")
        return None
    return os.path.join(class_folder, random.choice(files))

if __name__ == "__main__":
    print("Copying sign samples...\n")

    for class_id, name in CLASS_MAP.items():
        src = pick_one_image(class_id)
        if src is None:
            continue

        dest = os.path.join(DEST_ROOT, f"{name}_1.png")

        shutil.copy(src, dest)
        print(f"Copied {src} → {dest}")

    print("\nDone! All sign samples created in:", DEST_ROOT)
