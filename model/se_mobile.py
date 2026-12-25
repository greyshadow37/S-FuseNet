import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(SEBlock, self).__init__()
        reduced_channels = max(in_channels // reduction_ratio, 4)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()

        # Squeeze (global avg pooling)
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)

        # Excitation (MLP)
        y = self.fc(y).view(b, c, 1, 1)

        # Scale
        return x * y
class SEMobileNetV2(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(SEMobileNetV2, self).__init__()
        base_model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)

        self.features = base_model.features
        last_channel = base_model.last_channel  # 1280
        self.se = SEBlock(in_channels=last_channel, reduction_ratio=16)

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(last_channel, num_classes)
        )

    def forward(self, x):
        x = self.features(x)   # backbone features
        x = self.se(x)         # SE block
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)  # GAP
        x = self.classifier(x)
        return x
    
def create_model(num_classes, device):
    model = SEMobileNetV2(num_classes, pretrained=True)
    return model.to(device)

def freeze_backbone(model):
    for name, param in model.named_parameters():
        if "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

def unfreeze_finetune_layers(model):
    for name, param in model.named_parameters():
        if ("features.18" in name or 
            "se" in name or 
            "classifier" in name):
            param.requires_grad = True
        else:
            param.requires_grad = False
