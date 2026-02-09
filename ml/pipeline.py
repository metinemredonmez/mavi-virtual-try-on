"""
Virtual Try-On Pipeline
Ana AI Pipeline Orchestrator

4 Aşamalı Pipeline:
1. Human Parsing (Segmentation)
2. Pose Estimation
3. Garment Warping (TPS)
4. Image Generation (Diffusion/GAN)
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple
from dataclasses import dataclass
import logging
import time

from .config import PipelineConfig, default_config

logger = logging.getLogger(__name__)


@dataclass
class TryOnResult:
    """Try-On pipeline result"""
    success: bool
    result_image: Optional[Image.Image] = None
    parsing_map: Optional[np.ndarray] = None
    pose_keypoints: Optional[np.ndarray] = None
    warped_garment: Optional[Image.Image] = None
    processing_time: float = 0.0
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "processing_time": self.processing_time,
            "error_message": self.error_message,
        }


class VirtualTryOnPipeline:
    """
    Virtual Try-On Pipeline

    AI-powered clothing try-on system using deep learning.
    Supports both GAN and Diffusion-based generation.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        device: Optional[str] = None
    ):
        self.config = config or default_config
        self.device = device or self.config.inference.device

        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"

        self._models_loaded = False
        self._parsing_model = None
        self._pose_model = None
        self._warping_model = None
        self._generator_model = None

        logger.info(f"Pipeline initialized on device: {self.device}")

    def load_models(self) -> None:
        """Load all AI models"""
        logger.info("Loading AI models...")
        start_time = time.time()

        try:
            # Stage 1: Human Parsing
            if self.config.enable_parsing:
                self._load_parsing_model()

            # Stage 2: Pose Estimation
            if self.config.enable_pose:
                self._load_pose_model()

            # Stage 3: Warping
            if self.config.enable_warping:
                self._load_warping_model()

            # Stage 4: Generation
            if self.config.enable_generation:
                self._load_generation_model()

            self._models_loaded = True
            elapsed = time.time() - start_time
            logger.info(f"All models loaded in {elapsed:.2f}s")

        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise

    def _load_parsing_model(self) -> None:
        """Load human parsing model"""
        from .models.parsing import HumanParser

        self._parsing_model = HumanParser(
            num_classes=self.config.parsing.num_classes,
            backbone=self.config.parsing.backbone
        ).to(self.device)

        checkpoint_path = self.config.model_paths.get_path("parsing_model")
        if checkpoint_path.exists():
            self._parsing_model.load_state_dict(
                torch.load(checkpoint_path, map_location=self.device)
            )
        self._parsing_model.eval()
        logger.info("Human parsing model loaded")

    def _load_pose_model(self) -> None:
        """Load pose estimation model"""
        from .models.pose import PoseEstimator

        self._pose_model = PoseEstimator(
            num_keypoints=self.config.pose.num_keypoints
        ).to(self.device)

        checkpoint_path = self.config.model_paths.get_path("pose_body")
        if checkpoint_path.exists():
            self._pose_model.load_state_dict(
                torch.load(checkpoint_path, map_location=self.device)
            )
        self._pose_model.eval()
        logger.info("Pose estimation model loaded")

    def _load_warping_model(self) -> None:
        """Load garment warping model"""
        from .models.warping import GeometricMatchingModule

        self._warping_model = GeometricMatchingModule(
            input_channels=self.config.warping.gmm_input_channels,
            num_control_points=self.config.warping.num_control_points
        ).to(self.device)

        checkpoint_path = self.config.model_paths.get_path("gmm_model")
        if checkpoint_path.exists():
            self._warping_model.load_state_dict(
                torch.load(checkpoint_path, map_location=self.device)
            )
        self._warping_model.eval()
        logger.info("Warping model loaded")

    def _load_generation_model(self) -> None:
        """Load image generation model"""
        if self.config.generation.method == "diffusion":
            from .models.generation import DiffusionTryOn
            self._generator_model = DiffusionTryOn(
                steps=self.config.generation.diffusion_steps
            ).to(self.device)
        else:
            from .models.generation import TryOnGenerator
            self._generator_model = TryOnGenerator().to(self.device)

        checkpoint_path = self.config.model_paths.get_path("generator_model")
        if checkpoint_path.exists():
            self._generator_model.load_state_dict(
                torch.load(checkpoint_path, map_location=self.device)
            )
        self._generator_model.eval()
        logger.info(f"Generation model loaded (method: {self.config.generation.method})")

    @torch.no_grad()
    def __call__(
        self,
        person_image: Union[str, Path, Image.Image, np.ndarray],
        garment_image: Union[str, Path, Image.Image, np.ndarray],
        category: Optional[str] = None
    ) -> TryOnResult:
        """
        Run virtual try-on pipeline

        Args:
            person_image: Input person image
            garment_image: Garment image to try on
            category: Garment category (upper, lower, full)

        Returns:
            TryOnResult with result image and metadata
        """
        start_time = time.time()

        try:
            if not self._models_loaded:
                self.load_models()

            # Preprocess inputs
            person_tensor = self._preprocess_image(person_image)
            garment_tensor = self._preprocess_image(garment_image)

            # Stage 1: Human Parsing
            parsing_map = self._run_parsing(person_tensor)

            # Stage 2: Pose Estimation
            pose_heatmaps, keypoints = self._run_pose(person_tensor)

            # Stage 3: Create agnostic representation & Warp garment
            agnostic = self._create_agnostic(person_tensor, parsing_map, category)
            warped_garment = self._run_warping(garment_tensor, agnostic, pose_heatmaps)

            # Stage 4: Generate final image
            result_tensor = self._run_generation(agnostic, warped_garment, pose_heatmaps)

            # Compose final result
            final_image = self._compose_result(person_tensor, result_tensor, parsing_map, category)

            # Convert to PIL
            result_image = self._tensor_to_pil(final_image)

            elapsed = time.time() - start_time
            logger.info(f"Try-on completed in {elapsed:.2f}s")

            return TryOnResult(
                success=True,
                result_image=result_image,
                parsing_map=parsing_map.cpu().numpy() if parsing_map is not None else None,
                pose_keypoints=keypoints,
                warped_garment=self._tensor_to_pil(warped_garment),
                processing_time=elapsed
            )

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            return TryOnResult(
                success=False,
                error_message=str(e),
                processing_time=time.time() - start_time
            )

    def _preprocess_image(
        self,
        image: Union[str, Path, Image.Image, np.ndarray]
    ) -> torch.Tensor:
        """Preprocess input image to tensor"""
        # Load image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Resize
        target_size = self.config.generation.output_size
        image = image.resize((target_size[1], target_size[0]), Image.LANCZOS)

        # To tensor and normalize
        tensor = torch.from_numpy(np.array(image)).float()
        tensor = tensor.permute(2, 0, 1) / 255.0  # HWC -> CHW, [0,1]
        tensor = (tensor - 0.5) / 0.5  # [-1, 1]

        return tensor.unsqueeze(0).to(self.device)

    def _run_parsing(self, person: torch.Tensor) -> torch.Tensor:
        """Stage 1: Human Parsing"""
        if not self.config.enable_parsing or self._parsing_model is None:
            return None

        with torch.cuda.amp.autocast(enabled=self.config.inference.precision == "fp16"):
            parsing_output = self._parsing_model(person)
            parsing_map = torch.argmax(parsing_output, dim=1)

        return parsing_map

    def _run_pose(self, person: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """Stage 2: Pose Estimation"""
        if not self.config.enable_pose or self._pose_model is None:
            return None, None

        with torch.cuda.amp.autocast(enabled=self.config.inference.precision == "fp16"):
            heatmaps = self._pose_model(person)

        # Extract keypoints from heatmaps
        keypoints = self._extract_keypoints(heatmaps)

        return heatmaps, keypoints

    def _extract_keypoints(self, heatmaps: torch.Tensor) -> np.ndarray:
        """Extract keypoint coordinates from heatmaps"""
        B, K, H, W = heatmaps.shape
        keypoints = []

        for k in range(K):
            heatmap = heatmaps[0, k]
            idx = torch.argmax(heatmap)
            y, x = idx // W, idx % W
            confidence = heatmap[y, x].item()
            keypoints.append([x.item(), y.item(), confidence])

        return np.array(keypoints)

    def _create_agnostic(
        self,
        person: torch.Tensor,
        parsing: torch.Tensor,
        category: Optional[str] = None
    ) -> torch.Tensor:
        """Create agnostic person representation (remove target region)"""
        category = category or self.config.category

        if parsing is None:
            return person

        # Get mask for target region
        if category == "lower":
            target_classes = self.config.parsing.lower_body_classes
        elif category == "upper":
            target_classes = [4, 7]  # upper-clothes, dress
        else:
            target_classes = [4, 5, 6, 7]  # all clothing

        mask = torch.zeros_like(parsing, dtype=torch.float)
        for cls in target_classes:
            mask = mask + (parsing == cls).float()

        mask = mask.unsqueeze(1)  # [B, 1, H, W]

        # Remove target region
        agnostic = person * (1 - mask)

        return agnostic

    def _run_warping(
        self,
        garment: torch.Tensor,
        agnostic: torch.Tensor,
        pose: torch.Tensor
    ) -> torch.Tensor:
        """Stage 3: Garment Warping"""
        if not self.config.enable_warping or self._warping_model is None:
            return garment

        # Prepare input for GMM
        if pose is not None:
            person_repr = torch.cat([agnostic, pose], dim=1)
        else:
            person_repr = agnostic

        with torch.cuda.amp.autocast(enabled=self.config.inference.precision == "fp16"):
            theta = self._warping_model(person_repr, garment)
            warped = self._apply_tps(garment, theta)

        return warped

    def _apply_tps(self, image: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Apply Thin Plate Spline transformation"""
        B, C, H, W = image.shape
        grid_size = self.config.warping.grid_size

        # Create sampling grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=self.device),
            torch.linspace(-1, 1, W, device=self.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

        # Apply transformation (simplified)
        # Full TPS implementation in models/warping/tps.py
        warped_grid = grid + theta.view(B, 1, 1, 2)
        warped_grid = warped_grid.clamp(-1, 1)

        return F.grid_sample(image, warped_grid, mode='bilinear', padding_mode='border')

    def _run_generation(
        self,
        agnostic: torch.Tensor,
        warped_garment: torch.Tensor,
        pose: torch.Tensor
    ) -> torch.Tensor:
        """Stage 4: Image Generation"""
        if not self.config.enable_generation or self._generator_model is None:
            return warped_garment

        # Prepare input
        if pose is not None:
            gen_input = torch.cat([agnostic, warped_garment, pose], dim=1)
        else:
            gen_input = torch.cat([agnostic, warped_garment], dim=1)

        with torch.cuda.amp.autocast(enabled=self.config.inference.precision == "fp16"):
            if self.config.generation.method == "diffusion":
                result = self._generator_model.sample(
                    gen_input,
                    guidance_scale=self.config.generation.guidance_scale
                )
            else:
                result = self._generator_model(gen_input)

        return result

    def _compose_result(
        self,
        person: torch.Tensor,
        generated: torch.Tensor,
        parsing: torch.Tensor,
        category: Optional[str] = None
    ) -> torch.Tensor:
        """Compose final result image"""
        category = category or self.config.category

        if parsing is None:
            return generated

        # Get target region mask
        if category == "lower":
            target_classes = self.config.parsing.lower_body_classes
        elif category == "upper":
            target_classes = [4, 7]
        else:
            target_classes = [4, 5, 6, 7]

        mask = torch.zeros_like(parsing, dtype=torch.float)
        for cls in target_classes:
            mask = mask + (parsing == cls).float()

        mask = mask.unsqueeze(1)

        # Smooth mask edges
        mask = F.avg_pool2d(mask, kernel_size=5, stride=1, padding=2)

        # Compose
        result = person * (1 - mask) + generated * mask

        return result

    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """Convert tensor to PIL Image"""
        if tensor is None:
            return None

        tensor = tensor.squeeze(0)
        tensor = (tensor * 0.5 + 0.5).clamp(0, 1)
        tensor = (tensor * 255).byte()
        tensor = tensor.permute(1, 2, 0).cpu().numpy()

        return Image.fromarray(tensor)


# Factory function
def create_pipeline(category: str = "lower", **kwargs) -> VirtualTryOnPipeline:
    """Create pipeline for specific category"""
    if category == "lower":
        config = PipelineConfig.for_jeans()
    elif category == "upper":
        config = PipelineConfig.for_upper()
    else:
        config = PipelineConfig()

    return VirtualTryOnPipeline(config=config, **kwargs)
