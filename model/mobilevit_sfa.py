import torch
import torch.nn as nn
import timm

class SFA(nn.Module):
    """Sequential Fusion Attention (SFA)"""
    def __init__(self, channels, reduction=16):
        super(SFA, self).__init__()
        self.channel_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        # Channel Attention
        avg_out = self.channel_avg_pool(x).view(b, c)
        max_out = self.channel_max_pool(x).view(b, c)
        channel_out = self.channel_fc(avg_out + max_out).view(b, c, 1, 1)
        x_channel = x * channel_out
        # Spatial Attention
        avg_spatial = torch.mean(x_channel, dim=1, keepdim=True)
        max_spatial = torch.max(x_channel, dim=1, keepdim=True)[0]
        spatial_out = self.spatial_conv(torch.cat([avg_spatial, max_spatial], dim=1))
        x_spatial = x_channel * self.spatial_sigmoid(spatial_out)
        # Fusion
        fused = torch.cat([x_channel, x_spatial], dim=1)
        gate_out = self.gate(fused)
        x_fused = x_channel * gate_out + x_spatial * (1 - gate_out)
        return x_fused

class SFAMobileViT(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(SFAMobileViT, self).__init__()
        self.model = timm.create_model('mobilevit_s', pretrained=pretrained, num_classes=0)

        # Add SFA at different scales
        self.sfa0 = SFA(channels=32)
        self.sfa1 = SFA(channels=64)
        self.sfa2 = SFA(channels=96)

        # Dynamically compute output features
        self.num_features = self._get_num_features()

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(self.num_features, num_classes)
        )

    def _get_num_features(self):
        # Forward a dummy tensor to check the flattened feature size
        with torch.no_grad():
            x = torch.randn(1, 3, 224, 224)
            x = self.model.stem(x)
            x = self.model.stages[0](x)
            x = self.sfa0(x)
            x = self.model.stages[1](x)
            x = self.sfa1(x)
            x = self.model.stages[2](x)
            x = self.sfa2(x)
            x = self.model.stages[3](x)
            x = self.model.stages[4](x)
            x = nn.AdaptiveAvgPool2d(1)(x)
            return x.flatten(1).shape[1]


    def forward(self, x):
        x = self.model.stem(x)        # [B, 16, 112, 112]
        x = self.model.stages[0](x)        # [B, 32, 112, 112]
        x = self.sfa0(x)
        x = self.model.stages[1](x)        # [B, 64, 56, 56]
        x = self.sfa1(x)
        x = self.model.stages[2](x)        # [B, 96, 28, 28]
        x = self.sfa2(x)
        x = self.model.stages[3](x)        # Transformer 1
        x = self.model.stages[4](x)        # Transformer 2 + head conv
        x = self.head(x)
        return x

def create_model(num_classes, device):
    model = SFAMobileViT(num_classes=num_classes, pretrained=True)
    return model.to(device)

def freeze_backbone(model):
    for name, param in model.named_parameters():
        if "head" not in name:
            param.requires_grad = False

def unfreeze_finetune_layers(model):
    for name, param in model.named_parameters():
        if any(k in name for k in ["stages.3", "stages.4", "sfa", "head"]):
            param.requires_grad = True
        else:
            param.requires_grad = False
