"""
Try-On Image Generation Models
GAN ve Diffusion tabanlı görüntü üretimi

Final try-on görüntüsünü oluşturur.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class ResidualBlock(nn.Module):
    """Residual block with instance normalization"""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SPADEBlock(nn.Module):
    """SPADE (Spatially-Adaptive Normalization) Block"""

    def __init__(self, channels: int, label_channels: int):
        super().__init__()

        self.norm = nn.InstanceNorm2d(channels, affine=False)

        hidden = 128
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_channels, hidden, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.mlp_gamma = nn.Conv2d(hidden, channels, 3, padding=1)
        self.mlp_beta = nn.Conv2d(hidden, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, segmap: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)

        # Resize segmap to match x
        segmap = F.interpolate(segmap, size=x.shape[2:], mode='nearest')

        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)

        return normalized * (1 + gamma) + beta


class TryOnGenerator(nn.Module):
    """
    Try-On Generator (TOM - Try-On Module)

    U-Net style generator with skip connections.
    Takes agnostic person + warped garment → final image.

    Args:
        input_channels: Input channels (agnostic + garment + pose)
        output_channels: Output channels (RGB)
        base_filters: Base filter count
        num_res_blocks: Number of residual blocks
    """

    def __init__(
        self,
        input_channels: int = 28,  # 3 agnostic + 3 warped + 22 pose
        output_channels: int = 3,
        base_filters: int = 64,
        num_res_blocks: int = 9
    ):
        super().__init__()

        # Initial convolution
        self.initial = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, base_filters, 7),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True)
        )

        # Encoder (downsampling)
        self.down1 = nn.Sequential(
            nn.Conv2d(base_filters, base_filters * 2, 3, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 2),
            nn.ReLU(inplace=True)
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(base_filters * 2, base_filters * 4, 3, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 4),
            nn.ReLU(inplace=True)
        )

        self.down3 = nn.Sequential(
            nn.Conv2d(base_filters * 4, base_filters * 8, 3, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 8),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(base_filters * 8) for _ in range(num_res_blocks)]
        )

        # Decoder (upsampling)
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_filters * 4),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 8, base_filters * 2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_filters * 2),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 4, base_filters, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True)
        )

        # Final convolution
        self.final = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_filters * 2, output_channels, 7),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate try-on image

        Args:
            x: Concatenated input [B, C, H, W]
               (agnostic + warped_garment + pose_heatmaps)

        Returns:
            Generated image [B, 3, H, W] in range [-1, 1]
        """
        # Encoder
        e0 = self.initial(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)

        # Residual
        r = self.res_blocks(e3)

        # Decoder with skip connections
        d1 = self.up1(r)
        d1 = torch.cat([d1, e2], dim=1)  # Skip connection

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e1], dim=1)  # Skip connection

        d3 = self.up3(d2)
        d3 = torch.cat([d3, e0], dim=1)  # Skip connection

        return self.final(d3)


class DiffusionTryOn(nn.Module):
    """
    Diffusion-based Try-On Generator

    Stable Diffusion / ControlNet style generation.
    Produces higher quality results than GAN.

    Args:
        steps: DDIM inference steps
        time_embed_dim: Time embedding dimension
        base_channels: Base channel count
    """

    def __init__(
        self,
        steps: int = 50,
        time_embed_dim: int = 256,
        base_channels: int = 128
    ):
        super().__init__()

        self.steps = steps
        self.time_embed_dim = time_embed_dim

        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )

        # Condition encoder (processes person + garment)
        self.cond_encoder = nn.Sequential(
            nn.Conv2d(28, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1)
        )

        # UNet backbone
        self.down_blocks = nn.ModuleList([
            self._make_down_block(base_channels + 3, base_channels),
            self._make_down_block(base_channels, base_channels * 2),
            self._make_down_block(base_channels * 2, base_channels * 4)
        ])

        self.mid_block = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.GroupNorm(8, base_channels * 4),
            nn.SiLU(),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1)
        )

        self.up_blocks = nn.ModuleList([
            self._make_up_block(base_channels * 8, base_channels * 2),
            self._make_up_block(base_channels * 4, base_channels),
            self._make_up_block(base_channels * 2, base_channels)
        ])

        # Output projection
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 3, 3, padding=1)
        )

        # Noise schedule (pre-computed)
        self._setup_schedule()

    def _make_down_block(self, in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU()
        )

    def _make_up_block(self, in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU()
        )

    def _setup_schedule(self):
        """Setup noise schedule for diffusion"""
        betas = torch.linspace(0.0001, 0.02, 1000)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod))

    def forward(
        self,
        noisy_image: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict noise in noisy image

        Args:
            noisy_image: Noisy image [B, 3, H, W]
            timestep: Diffusion timestep [B]
            condition: Condition features [B, C, H, W]

        Returns:
            Predicted noise [B, 3, H, W]
        """
        # Time embedding
        t_emb = self.time_embed(timestep.float().unsqueeze(-1))

        # Encode condition
        cond_feat = self.cond_encoder(condition)

        # Combine with noisy image
        x = torch.cat([noisy_image, cond_feat], dim=1)

        # Down path with skip connections
        skips = []
        for down in self.down_blocks:
            x = down(x)
            skips.append(x)

        # Middle
        x = self.mid_block(x)

        # Up path
        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = torch.cat([x, skip], dim=1)
            x = up(x)

        return self.out(x)

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        guidance_scale: float = 2.5,
        num_steps: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate image using DDIM sampling

        Args:
            condition: Condition (agnostic + garment + pose)
            guidance_scale: Classifier-free guidance scale
            num_steps: Number of sampling steps

        Returns:
            Generated image [B, 3, H, W]
        """
        steps = num_steps or self.steps
        B = condition.size(0)
        H, W = condition.shape[2:]
        device = condition.device

        # Start from noise
        x = torch.randn(B, 3, H, W, device=device)

        # DDIM timesteps
        timesteps = torch.linspace(999, 0, steps, device=device).long()

        for i, t in enumerate(timesteps):
            t_batch = t.expand(B)

            # Predict noise
            noise_pred = self.forward(x, t_batch, condition)

            # DDIM step
            alpha = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod[timesteps[i + 1]] if i < len(timesteps) - 1 else torch.tensor(1.0)

            # Predicted x0
            pred_x0 = (x - torch.sqrt(1 - alpha) * noise_pred) / torch.sqrt(alpha)
            pred_x0 = pred_x0.clamp(-1, 1)

            # Direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_prev) * noise_pred

            # x_{t-1}
            x = torch.sqrt(alpha_prev) * pred_x0 + dir_xt

        return x.clamp(-1, 1)


class PatchDiscriminator(nn.Module):
    """
    PatchGAN Discriminator for adversarial training

    Classifies overlapping patches as real/fake.
    """

    def __init__(
        self,
        input_channels: int = 6,  # condition + generated
        base_filters: int = 64,
        num_layers: int = 3
    ):
        super().__init__()

        layers = [
            nn.Conv2d(input_channels, base_filters, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        nf = base_filters
        for i in range(1, num_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            layers.extend([
                nn.Conv2d(nf_prev, nf, 4, stride=2, padding=1),
                nn.InstanceNorm2d(nf),
                nn.LeakyReLU(0.2, inplace=True)
            ])

        # Final layers
        layers.extend([
            nn.Conv2d(nf, nf, 4, stride=1, padding=1),
            nn.InstanceNorm2d(nf),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf, 1, 4, stride=1, padding=1)
        ])

        self.model = nn.Sequential(*layers)

    def forward(
        self,
        input_image: torch.Tensor,
        target_image: torch.Tensor
    ) -> torch.Tensor:
        """
        Discriminate real/fake

        Returns patch-wise predictions
        """
        x = torch.cat([input_image, target_image], dim=1)
        return self.model(x)


class PerceptualLoss(nn.Module):
    """
    Perceptual Loss using VGG features

    Compares high-level features for better quality.
    """

    def __init__(self, layers: Tuple[str, ...] = ('relu1_2', 'relu2_2', 'relu3_3', 'relu4_3')):
        super().__init__()
        self.layers = layers

        # VGG19 features (will be loaded on first use)
        self.vgg = None
        self.layer_indices = {
            'relu1_2': 4,
            'relu2_2': 9,
            'relu3_3': 18,
            'relu4_3': 27
        }

    def _load_vgg(self, device: torch.device):
        """Lazy load VGG"""
        if self.vgg is None:
            from torchvision import models
            vgg = models.vgg19(weights='IMAGENET1K_V1').features
            vgg = vgg.eval().to(device)
            for param in vgg.parameters():
                param.requires_grad = False
            self.vgg = vgg

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute perceptual loss

        Args:
            pred: Predicted image [-1, 1]
            target: Target image [-1, 1]
        """
        self._load_vgg(pred.device)

        # Normalize to ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)

        pred = (pred * 0.5 + 0.5 - mean) / std
        target = (target * 0.5 + 0.5 - mean) / std

        loss = 0.0
        pred_feat = pred
        target_feat = target

        for i, layer in enumerate(self.vgg):
            pred_feat = layer(pred_feat)
            target_feat = layer(target_feat)

            layer_name = f'relu{(i // 5) + 1}_{(i % 5) + 1}'
            if layer_name in self.layers:
                loss += F.l1_loss(pred_feat, target_feat)

        return loss
