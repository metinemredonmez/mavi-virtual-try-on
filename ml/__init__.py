"""
Mavi Virtual Try-On ML Package
Enterprise-grade AI Pipeline for Textile Industry

4-Stage Pipeline:
1. Human Parsing - Vücut ve k1yafet segmentasyonu
2. Pose Estimation - Vücut poz tahminleme (25 keypoint)
3. Garment Warping - TPS ile k1yafet deformasyonu
4. Image Generation - Diffusion/GAN ile final görüntü
"""

from .config import (
    PipelineConfig,
    ParsingConfig,
    PoseConfig,
    WarpingConfig,
    GenerationConfig,
    InferenceConfig,
    OllamaConfig,
    default_config,
)

from .pipeline import (
    VirtualTryOnPipeline,
    TryOnResult,
    create_pipeline,
)

from .models import (
    # Parsing
    HumanParser,
    # Pose
    PoseEstimator,
    # Warping
    GeometricMatchingModule,
    # Generation
    TryOnGenerator,
    DiffusionTryOn,
)

__version__ = "1.0.0"
__author__ = "Mavi Virtual Try-On Team"

__all__ = [
    # Config
    "PipelineConfig",
    "ParsingConfig",
    "PoseConfig",
    "WarpingConfig",
    "GenerationConfig",
    "InferenceConfig",
    "OllamaConfig",
    "default_config",
    # Pipeline
    "VirtualTryOnPipeline",
    "TryOnResult",
    "create_pipeline",
    # Models
    "HumanParser",
    "PoseEstimator",
    "GeometricMatchingModule",
    "TryOnGenerator",
    "DiffusionTryOn",
]
