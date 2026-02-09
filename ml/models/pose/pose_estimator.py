"""
Pose Estimation Model
OpenPose tabanlı insan vücut poz tahminleme

25 keypoint (COCO + foot):
- Nose, Neck, Shoulders, Elbows, Wrists
- Hips, Knees, Ankles
- Eyes, Ears
- Toes, Heels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class VGGBlock(nn.Module):
    """VGG-style conv block"""

    def __init__(self, in_channels: int, out_channels: int, num_convs: int = 2):
        super().__init__()
        layers = []
        for i in range(num_convs):
            layers.extend([
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True)
            ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StageBlock(nn.Module):
    """OpenPose stage block for iterative refinement"""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = 128):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x)


class PoseEstimator(nn.Module):
    """
    Pose Estimation Network (OpenPose-style)

    VGG backbone + multi-stage refinement.
    Outputs heatmaps for keypoint locations.

    Args:
        num_keypoints: Number of body keypoints (default: 25)
        num_stages: Number of refinement stages (default: 6)
    """

    def __init__(
        self,
        num_keypoints: int = 25,
        num_stages: int = 6
    ):
        super().__init__()

        self.num_keypoints = num_keypoints
        self.num_stages = num_stages

        # VGG backbone (first 10 layers)
        self.backbone = nn.Sequential(
            VGGBlock(3, 64, 2),
            nn.MaxPool2d(2, 2),
            VGGBlock(64, 128, 2),
            nn.MaxPool2d(2, 2),
            VGGBlock(128, 256, 4),
            nn.MaxPool2d(2, 2),
            VGGBlock(256, 512, 2),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Stage 1
        self.stage1 = StageBlock(128, num_keypoints + 1)  # +1 for background

        # Stages 2-6 (refinement)
        self.stages = nn.ModuleList([
            StageBlock(128 + num_keypoints + 1, num_keypoints + 1)
            for _ in range(num_stages - 1)
        ])

        # PAF (Part Affinity Fields) branches
        self.paf_stage1 = StageBlock(128, num_keypoints * 2)  # x,y for each limb
        self.paf_stages = nn.ModuleList([
            StageBlock(128 + num_keypoints * 2, num_keypoints * 2)
            for _ in range(num_stages - 1)
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        return_all_stages: bool = False
    ) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input image [B, 3, H, W]
            return_all_stages: Return heatmaps from all stages

        Returns:
            Heatmaps [B, num_keypoints+1, H/8, W/8]
        """
        # Backbone features
        features = self.backbone(x)

        all_heatmaps = []

        # Stage 1
        heatmaps = self.stage1(features)
        all_heatmaps.append(heatmaps)

        # Refinement stages
        for stage in self.stages:
            stage_input = torch.cat([features, heatmaps], dim=1)
            heatmaps = stage(stage_input)
            all_heatmaps.append(heatmaps)

        if return_all_stages:
            return torch.stack(all_heatmaps, dim=1)

        # Return final stage heatmaps (excluding background)
        return heatmaps[:, :self.num_keypoints]

    def get_keypoints(
        self,
        x: torch.Tensor,
        threshold: float = 0.1
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Extract keypoint coordinates from heatmaps

        Args:
            x: Input image
            threshold: Confidence threshold

        Returns:
            keypoints: [B, num_keypoints, 3] (x, y, confidence)
            heatmaps: Raw heatmaps
        """
        heatmaps = self.forward(x)
        B, K, H, W = heatmaps.shape

        # Scale factor for coordinates
        scale_x = x.shape[3] / W
        scale_y = x.shape[2] / H

        keypoints = []

        for b in range(B):
            batch_kpts = []
            for k in range(K):
                hm = heatmaps[b, k]
                conf, idx = torch.max(hm.view(-1), 0)
                y = (idx // W).float() * scale_y
                x_coord = (idx % W).float() * scale_x

                if conf > threshold:
                    batch_kpts.append([x_coord.item(), y.item(), conf.item()])
                else:
                    batch_kpts.append([0.0, 0.0, 0.0])

            keypoints.append(batch_kpts)

        return np.array(keypoints), heatmaps

    def get_pose_representation(
        self,
        x: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Get pose representation for try-on pipeline

        Returns pose heatmaps resized to target size
        """
        heatmaps = self.forward(x)

        if target_size is not None:
            heatmaps = F.interpolate(
                heatmaps,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )

        return heatmaps


class LightweightPoseEstimator(nn.Module):
    """
    Lightweight Pose Estimator for mobile/edge deployment

    Uses MobileNet-style depthwise separable convolutions
    """

    def __init__(self, num_keypoints: int = 25):
        super().__init__()

        self.num_keypoints = num_keypoints

        # Depthwise separable conv helper
        def ds_conv(in_ch, out_ch, stride=1):
            return nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ds_conv(32, 64, 2),
            ds_conv(64, 128, 2),
            ds_conv(128, 128),
            ds_conv(128, 256, 2),
            ds_conv(256, 256),
            ds_conv(256, 512)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_keypoints, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        heatmaps = self.decoder(features)
        return heatmaps


# Alias for compatibility
OpenPoseEstimator = PoseEstimator
