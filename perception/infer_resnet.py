# infer_resnet.py
import sys, os, json
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms as T
from perception.models_resnet import get_resnet18

def load_model(path, device, num_classes):
    model = get_resnet18(num_classes=num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model

def infer_image(img_path, model, classes, device):
    img = Image.open(img_path).convert("RGB")
    tr = T.Compose([T.Resize((64,64)), T.ToTensor(),
                    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    x = tr(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0].cpu().tolist()
        pred = int(out.argmax(1).item())
    return pred, probs

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "D:/traffic-smart/results/resnet_warmup/resnet_warmup_best.pth"
    classes = json.load(open("D:/traffic-smart/data/processed/classes.json"))
    model = load_model(model_path, device, num_classes=len(classes))
    # arg1: image path
    ip = sys.argv[1] if len(sys.argv)>1 else "D:/traffic-smart/data/processed/test/0"
    # if folder, run first image
    if os.path.isdir(ip):
        files = [f for f in os.listdir(ip) if f.lower().endswith(".png")]
        ip = os.path.join(ip, files[0])
    pred, probs = infer_image(ip, model, classes, device)
    print("Image:", ip)
    print("Pred:", pred, "Label:", classes[pred])
    # print top 5 probs
    topk = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:5]
    print("Top-5:", [(classes[i], round(p,4)) for i,p in topk])
