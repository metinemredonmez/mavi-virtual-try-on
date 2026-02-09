"""
Geometric Matching Module (GMM)
TPS (Thin Plate Spline) warping for garment deformation

Kıyafeti vücuda uygun şekilde deforme eder.
Control points ile smooth deformasyon sağlar.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class FeatureExtractor(nn.Module):
    """Feature extractor for correlation"""

    def __init__(self, input_channels: int, output_channels: int = 256):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, output_channels, 4, 2, 1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return x


class CorrelationLayer(nn.Module):
    """Correlation layer for feature matching"""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        feature_a: torch.Tensor,
        feature_b: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute correlation between two feature maps

        Args:
            feature_a: [B, C, H, W]
            feature_b: [B, C, H, W]

        Returns:
            Correlation map [B, H*W, H, W]
        """
        B, C, H, W = feature_a.shape

        # Reshape for correlation
        a = feature_a.view(B, C, -1)  # [B, C, H*W]
        b = feature_b.view(B, C, -1)  # [B, C, H*W]

        # Normalize
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)

        # Correlation
        corr = torch.bmm(a.transpose(1, 2), b)  # [B, H*W, H*W]
        corr = corr.view(B, H * W, H, W)

        return corr


class RegressionNetwork(nn.Module):
    """Regression network for TPS parameters"""

    def __init__(self, input_channels: int, num_control_points: int = 25):
        super().__init__()

        self.num_control_points = num_control_points

        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_control_points * 2)  # x,y for each point
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, self.num_control_points, 2)


class TPSGridGen(nn.Module):
    """
    Thin Plate Spline Grid Generator

    Generates sampling grid from control point displacements
    """

    def __init__(
        self,
        target_height: int,
        target_width: int,
        num_control_points: int = 25
    ):
        super().__init__()

        self.target_height = target_height
        self.target_width = target_width
        self.num_control_points = num_control_points

        # Grid size
        grid_size = int(np.sqrt(num_control_points))

        # Create control point grid
        axis_coords = np.linspace(-1, 1, grid_size)
        ctrl_pts = np.stack(np.meshgrid(axis_coords, axis_coords), axis=-1)
        ctrl_pts = ctrl_pts.reshape(-1, 2)

        # Create target grid
        target_grid_y, target_grid_x = np.meshgrid(
            np.linspace(-1, 1, target_height),
            np.linspace(-1, 1, target_width),
            indexing='ij'
        )
        target_grid = np.stack([target_grid_x, target_grid_y], axis=-1)
        target_grid = target_grid.reshape(-1, 2)

        # Register buffers
        self.register_buffer('ctrl_pts', torch.from_numpy(ctrl_pts).float())
        self.register_buffer('target_grid', torch.from_numpy(target_grid).float())

        # Compute TPS kernel matrix
        K = self._compute_kernel(ctrl_pts, ctrl_pts)
        P = np.concatenate([np.ones((num_control_points, 1)), ctrl_pts], axis=1)

        L = np.zeros((num_control_points + 3, num_control_points + 3))
        L[:num_control_points, :num_control_points] = K
        L[:num_control_points, num_control_points:] = P
        L[num_control_points:, :num_control_points] = P.T

        L_inv = np.linalg.inv(L + 1e-6 * np.eye(num_control_points + 3))
        self.register_buffer('L_inv', torch.from_numpy(L_inv).float())

    def _compute_kernel(self, pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
        """Compute TPS kernel (U function)"""
        diff = pts_a[:, np.newaxis, :] - pts_b[np.newaxis, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)
        dist_sq[dist_sq == 0] = 1
        kernel = dist_sq * np.log(dist_sq + 1e-6) / 2
        return kernel

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Generate sampling grid from control point displacements

        Args:
            theta: Control point displacements [B, num_points, 2]

        Returns:
            Sampling grid [B, H, W, 2]
        """
        B = theta.size(0)
        device = theta.device

        # Get target control points
        ctrl_pts_displaced = self.ctrl_pts.unsqueeze(0) + theta

        # Build target vector for TPS
        Y = torch.cat([
            ctrl_pts_displaced,
            torch.zeros(B, 3, 2, device=device)
        ], dim=1)

        # Solve for weights
        W = torch.bmm(self.L_inv.unsqueeze(0).expand(B, -1, -1), Y)

        # Generate grid points
        grid = self._apply_tps(W, ctrl_pts_displaced)
        grid = grid.view(B, self.target_height, self.target_width, 2)

        return grid

    def _apply_tps(self, W: torch.Tensor, ctrl_pts: torch.Tensor) -> torch.Tensor:
        """Apply TPS transformation to target grid"""
        B = W.size(0)
        device = W.device

        N = self.target_grid.size(0)
        K = self.num_control_points

        # Compute distances to control points
        target = self.target_grid.unsqueeze(0).expand(B, -1, -1)  # [B, N, 2]
        ctrl = ctrl_pts.unsqueeze(1).expand(-1, N, -1, -1)  # [B, N, K, 2]

        diff = target.unsqueeze(2) - ctrl  # [B, N, K, 2]
        dist_sq = torch.sum(diff ** 2, dim=-1)  # [B, N, K]
        dist_sq = torch.clamp(dist_sq, min=1e-6)

        kernel = dist_sq * torch.log(dist_sq) / 2  # [B, N, K]

        # Apply transformation
        # W[:, :K] = control weights, W[:, K:] = affine params
        ctrl_weights = W[:, :K]  # [B, K, 2]
        affine = W[:, K:]  # [B, 3, 2]

        # TPS part
        tps_part = torch.bmm(kernel, ctrl_weights)  # [B, N, 2]

        # Affine part
        ones = torch.ones(B, N, 1, device=device)
        P = torch.cat([ones, target], dim=2)  # [B, N, 3]
        affine_part = torch.bmm(P, affine)  # [B, N, 2]

        return tps_part + affine_part


class GeometricMatchingModule(nn.Module):
    """
    Geometric Matching Module (GMM)

    Learns to warp garments to fit body shape using TPS.

    Args:
        input_channels: Person representation channels
        num_control_points: TPS control points (grid_size^2)
    """

    def __init__(
        self,
        input_channels: int = 22,
        num_control_points: int = 25,
        feature_channels: int = 256
    ):
        super().__init__()

        self.num_control_points = num_control_points

        # Feature extractors
        self.feature_person = FeatureExtractor(input_channels, feature_channels)
        self.feature_garment = FeatureExtractor(3, feature_channels)  # RGB garment

        # Correlation
        self.correlation = CorrelationLayer()

        # Regression
        feature_size = 16  # After 4x downsampling from 256
        self.regression = RegressionNetwork(
            feature_size * feature_size,  # Correlation map channels
            num_control_points
        )

    def forward(
        self,
        person_representation: torch.Tensor,
        garment: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict TPS parameters

        Args:
            person_representation: Agnostic + pose [B, C, H, W]
            garment: Garment image [B, 3, H, W]

        Returns:
            theta: TPS control point displacements [B, num_points, 2]
        """
        # Extract features
        feat_person = self.feature_person(person_representation)
        feat_garment = self.feature_garment(garment)

        # Correlation
        corr = self.correlation(feat_person, feat_garment)

        # Regress TPS parameters
        theta = self.regression(corr)

        return theta

    def warp_garment(
        self,
        garment: torch.Tensor,
        theta: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Warp garment using predicted TPS parameters

        Args:
            garment: Input garment [B, 3, H, W]
            theta: TPS parameters [B, num_points, 2]
            target_size: Output size (H, W)

        Returns:
            Warped garment [B, 3, H, W]
        """
        B, C, H, W = garment.shape

        if target_size is None:
            target_size = (H, W)

        # Generate grid
        grid_gen = TPSGridGen(target_size[0], target_size[1], self.num_control_points)
        grid_gen = grid_gen.to(garment.device)

        grid = grid_gen(theta)

        # Apply grid sampling
        warped = F.grid_sample(
            garment,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False
        )

        return warped


class FlowBasedWarping(nn.Module):
    """
    Alternative flow-based warping

    Predicts dense flow field instead of TPS parameters
    """

    def __init__(self, input_channels: int = 22):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels + 3, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 2, 4, 2, 1),
            nn.Tanh()
        )

    def forward(
        self,
        person_representation: torch.Tensor,
        garment: torch.Tensor
    ) -> torch.Tensor:
        """Predict flow field"""
        x = torch.cat([person_representation, garment], dim=1)
        features = self.encoder(x)
        flow = self.decoder(features)
        return flow

    def warp(self, garment: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Apply flow-based warping"""
        B, _, H, W = garment.shape

        # Create base grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=garment.device),
            torch.linspace(-1, 1, W, device=garment.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        grid = grid.expand(B, -1, -1, -1)

        # Add flow
        flow = flow.permute(0, 2, 3, 1)  # [B, H, W, 2]
        warped_grid = grid + flow

        return F.grid_sample(
            garment,
            warped_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False
        )
