import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights


# ---------------------------------------------------------
# Sequential Fusion Attention (Paper-faithful implementation)
# ---------------------------------------------------------
class SequentialFusionAttention(nn.Module):
    def __init__(self, in_channels, groups=4, reduction_ratio=8, kernel_size=7):
        """
        Args:
            in_channels (int): Number of input channels.
            groups (int): Number of channel groups (split along channel dim).
            reduction_ratio (int): Channel reduction ratio for CA.
            kernel_size (int): Kernel size for strip pooling in SA.
        """
        super().__init__()
        assert in_channels % groups == 0, "in_channels must be divisible by groups"
        self.groups = groups
        self.group_channels = in_channels // groups
        self.reduction_ratio = reduction_ratio
        self.kernel_size = kernel_size

        # Define attention modules for each group
        self.group_modules = nn.ModuleList([
            self._make_group_attention(self.group_channels, reduction_ratio, kernel_size)
            for _ in range(groups)
        ])

    def _make_group_attention(self, in_ch, reduction_ratio, kernel_size):
        reduced_ch = max(in_ch // reduction_ratio, 4)

        # ---- Channel Attention Branch ----
        channel_mlp = nn.Sequential(
            nn.Linear(in_ch, reduced_ch, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_ch, in_ch, bias=False),
            nn.Sigmoid()
        )

        # ---- Spatial Attention Branch (Strip Pooling) ----
        spatial_conv_h = nn.Conv2d(1, 1, kernel_size=(kernel_size, 1), padding=(kernel_size // 2, 0), bias=False)
        spatial_conv_w = nn.Conv2d(1, 1, kernel_size=(1, kernel_size), padding=(0, kernel_size // 2), bias=False)

        return nn.ModuleDict({
            "channel_mlp": channel_mlp,
            "spatial_conv_h": spatial_conv_h,
            "spatial_conv_w": spatial_conv_w,
        })

    def forward(self, x):
        # Split feature maps into groups along channel dimension
        groups = torch.chunk(x, self.groups, dim=1)
        outputs = []

        for idx, (xi, att) in enumerate(zip(groups, self.group_modules)):
            b, c, h, w = xi.size()

            # ---- Channel Attention ----
            avg_pool = F.adaptive_avg_pool2d(xi, 1).view(b, c)
            ca_weight = att["channel_mlp"](avg_pool).view(b, c, 1, 1)
            xi_ca = xi * ca_weight

            # ---- Spatial Attention (strip pooling) ----
            avg_map = torch.mean(xi_ca, dim=1, keepdim=True)
            sa_h = att["spatial_conv_h"](avg_map)
            sa_w = att["spatial_conv_w"](avg_map)
            sa_weight = torch.sigmoid(sa_h + sa_w)

            xi_sa = xi_ca * sa_weight
            outputs.append(xi_sa)

        # Fuse all group outputs
        out = torch.cat(outputs, dim=1)
        return out


# ---------------------------------------------------------
# ShuffleNetV2 + True Sequential Fusion Attention
# ---------------------------------------------------------
class SFAShuffleNetV2(nn.Module):
    def __init__(self, num_classes, pretrained=True, groups=4, reduction_ratio=8):
        super().__init__()
        base_model = shufflenet_v2_x1_0(
            weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        )

        self.features = nn.Sequential(
            base_model.conv1,
            base_model.maxpool,
            base_model.stage2,
            base_model.stage3,
            base_model.stage4,
            base_model.conv5,
        )

        last_channel = 1024
        self.sfa = SequentialFusionAttention(
            in_channels=last_channel,
            groups=groups,
            reduction_ratio=reduction_ratio
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(last_channel, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.sfa(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ---------------------------------------------------------
# Helper functions for training control
# ---------------------------------------------------------
def create_model(num_classes, device):
    model = SFAShuffleNetV2(num_classes=num_classes, pretrained=True)
    return model.to(device)


def freeze_backbone(model):
    """Train classifier only."""
    for name, param in model.named_parameters():
        if "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def unfreeze_finetune_layers(model):
    """Fine-tune stage3, stage4, SFA, and classifier."""
    for name, param in model.named_parameters():
        if ("features.3" in name or   # stage3
            "features.4" in name or   # stage4
            "sfa" in name or 
            "classifier" in name):
            param.requires_grad = True
        else:
            param.requires_grad = False
