"""
Human Parsing Model
SCHP (Self Correction Human Parsing) ve U2Net tabanlı segmentasyon

Kıyafet bölgelerini tespit eder:
- Upper-clothes (4)
- Skirt (5)
- Pants (6)
- Dress (7)
- Arms, Legs, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ResidualBlock(nn.Module):
    """Residual Block with two convolutions"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling for multi-scale features"""

    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]

        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        feat5 = F.interpolate(self.global_pool(x), size=size, mode='bilinear', align_corners=False)

        out = torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1)
        return self.project(out)


class Decoder(nn.Module):
    """Decoder for upsampling and refinement"""

    def __init__(self, low_level_channels: int, num_classes: int):
        super().__init__()

        self.low_level_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False),  # 256 + 48
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )

    def forward(self, x: torch.Tensor, low_level_feat: torch.Tensor) -> torch.Tensor:
        low_level_feat = self.low_level_conv(low_level_feat)
        x = F.interpolate(x, size=low_level_feat.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, low_level_feat], dim=1)
        return self.classifier(x)


class HumanParser(nn.Module):
    """
    Human Parsing Network

    DeepLabV3+ tabanlı segmentation network.
    20 class parsing (ATR dataset format).

    Args:
        num_classes: Segment class sayısı (default: 20)
        backbone: Backbone network ('resnet50', 'resnet101')
    """

    def __init__(
        self,
        num_classes: int = 20,
        backbone: str = "resnet101"
    ):
        super().__init__()

        self.num_classes = num_classes

        # Encoder (ResNet backbone)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        # ResNet layers
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=1, dilation=2)

        # ASPP module
        self.aspp = ASPP(512, 256)

        # Decoder
        self.decoder = Decoder(64, num_classes)

        # Initialize weights
        self._init_weights()

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int = 1,
        dilation: int = 1
    ) -> nn.Sequential:
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input image [B, 3, H, W]

        Returns:
            Parsing logits [B, num_classes, H, W]
        """
        input_size = x.shape[2:]

        # Encoder
        x = self.conv1(x)
        low_level_feat = x  # Skip connection

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # ASPP
        x = self.aspp(x)

        # Decoder
        x = self.decoder(x, low_level_feat)

        # Upsample to original size
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)

        return x

    def get_parsing_map(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get parsing map with probabilities

        Returns:
            parsing_map: Class indices [B, H, W]
            probs: Class probabilities [B, num_classes, H, W]
        """
        logits = self.forward(x)
        probs = F.softmax(logits, dim=1)
        parsing_map = torch.argmax(probs, dim=1)
        return parsing_map, probs

    def get_body_mask(
        self,
        x: torch.Tensor,
        target_classes: Optional[list] = None
    ) -> torch.Tensor:
        """
        Get binary mask for specific body parts

        Args:
            x: Input image
            target_classes: List of class indices to mask

        Returns:
            Binary mask [B, 1, H, W]
        """
        if target_classes is None:
            # Default: all clothing (upper, skirt, pants, dress)
            target_classes = [4, 5, 6, 7]

        parsing_map, _ = self.get_parsing_map(x)

        mask = torch.zeros_like(parsing_map, dtype=torch.float)
        for cls in target_classes:
            mask = mask + (parsing_map == cls).float()

        return mask.unsqueeze(1)


# Alias for backward compatibility
SchpParser = HumanParser
