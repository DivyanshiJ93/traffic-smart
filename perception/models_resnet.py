# models_resnet.py  -- Fine-tuning version: unfreeze only layer4 + fc
import torch.nn as nn
from torchvision import models

def get_resnet18(num_classes=43, mode="finetune"):
    """
    mode = "warmup"   -> only train fc
    mode = "finetune" -> unfreeze layer4 + fc
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    if mode == "finetune":
        # Unfreeze last ResNet block
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Replace final FC
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for p in model.fc.parameters():
        p.requires_grad = True

    return model
