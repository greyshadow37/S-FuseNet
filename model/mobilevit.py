import torch
import torch.nn as nn
import timm

class MobileViTWrapper(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(MobileViTWrapper, self).__init__()
        # Load MobileViT-S model
        self.model = timm.create_model('mobilevit_s', pretrained=pretrained)
        in_features = self.model.head.in_features
        # Replace classifier head with global pooling, dropout, and linear layer
        self.model.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Global average pooling to reduce [batch, 640, 8, 8] to [batch, 640]
            nn.Flatten(),             # Ensure output is [batch, 640]
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)

def create_model(num_classes, device):
    model = MobileViTWrapper(num_classes=num_classes, pretrained=True)
    model = model.to(device)
    return model

def freeze_backbone(model):
    # Freeze all except classifier head
    for name, param in model.named_parameters():
        if "head" not in name:
            param.requires_grad = False

def unfreeze_finetune_layers(model):
    # Unfreeze last conv block and classifier head
    for name, param in model.named_parameters():
        if "blocks.4" in name or "head" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False