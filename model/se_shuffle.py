import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights

# ------------------------------
# Squeeze-and-Excitation (SE) Block
# ------------------------------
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
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# ------------------------------
# SE-Enhanced ShuffleNetV2 (Minimal Modification for Ablation)
# ------------------------------
class SEShuffleNetV2(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(SEShuffleNetV2, self).__init__()
        self.base_model = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Extract channel count from original fc (1024)
        last_channel = self.base_model.fc.in_features
        
        # Insert SE after conv5 (on 1024-ch features)
        self.se = SEBlock(in_channels=last_channel, reduction_ratio=16)
        
        # Replace original fc with SE-aware classifier (pool + Dropout + Linear)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(last_channel, num_classes)
        )
        
        # Detach original fc (we won't use it)
        self.base_model.fc = nn.Identity()  # Placeholder to avoid errors

    def forward(self, x):
        # Initial layers (conv1 includes conv+bn+relu)
        x = self.base_model.conv1(x)
        x = self.base_model.maxpool(x)

        # Stages
        x = self.base_model.stage2(x)
        x = self.base_model.stage3(x)
        x = self.base_model.stage4(x)

        # Final conv5 block (includes conv+bn+relu)
        x = self.base_model.conv5(x)

        # Apply SE block
        x = self.se(x)

        # Global pooling + classifier
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ------------------------------
# Helper Functions (Aligned with Original)
# ------------------------------
def create_model(num_classes, device):
    # Load SE-ShuffleNetV2 with pretrained weights (mirrors original)
    model = SEShuffleNetV2(num_classes, pretrained=True)
    model = model.to(device)
    return model

def freeze_backbone(model):
    # Freeze all layers except the classifier head (mirrors original: except fc)
    # Treat SE as part of head for consistency
    for name, param in model.named_parameters():
        if "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

def unfreeze_finetune_layers(model):
    # Unfreeze stage3, stage4, and head (SE + classifier) for fine-tuning
    # Mirrors original exactly
    for name, param in model.named_parameters():
        if "stage3" in name or "stage4" in name or "se" in name or "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False