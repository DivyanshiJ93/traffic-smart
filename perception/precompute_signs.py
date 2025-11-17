import os, json
from PIL import Image
import torch
import torchvision.transforms as T
from perception.models_resnet import get_resnet18

# FOLDER WHERE SAMPLE SIGN IMAGES ARE STORED
SIGN_FOLDER = "D:/traffic-smart/rl/sign_samples"

# OUTPUT FILE
OUT_PATH = "D:/traffic-smart/rl/sign_features.json"

# PATH TO YOUR FINE-TUNED MODEL
MODEL_PATH = "D:/traffic-smart/results/resnet_finetuned/resnet_finetuned_best.pth"

def load_model(device, num_classes=43):
    model = get_resnet18(num_classes=num_classes, mode="finetune")
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

def preprocess_image(img):
    tr = T.Compose([
        T.Resize((64,64)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    return tr(img).unsqueeze(0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    feature_dict = {}

    for file in os.listdir(SIGN_FOLDER):
        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        label_name = file.split("_")[0]   # e.g., "stop" from "stop_1.png"
        img_path = os.path.join(SIGN_FOLDER, file)
        img = Image.open(img_path).convert("RGB")

        x = preprocess_image(img).to(device)

        with torch.no_grad():
            out = model(x)
            probs = torch.softmax(out, dim=1)[0].cpu().tolist()

        if label_name not in feature_dict:
            feature_dict[label_name] = []
        feature_dict[label_name].append(probs)

        print(f"Processed {file}")

    with open(OUT_PATH, "w") as f:
        json.dump(feature_dict, f, indent=2)

    print("\nSaved features to:", OUT_PATH)

if __name__ == "__main__":
    main()
