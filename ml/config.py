"""
Virtual Try-On ML Configuration
AI Model ve Pipeline Konfigürasyonları
"""

from dataclasses import dataclass, field
from typing import Optional, Literal
from pathlib import Path


@dataclass
class ModelPaths:
    """Model checkpoint paths"""
    base_dir: Path = Path("./checkpoints")

    # Human Parsing
    parsing_model: str = "schp_atr.pth"

    # Pose Estimation
    pose_body: str = "openpose_body.pth"
    pose_hand: str = "openpose_hand.pth"

    # Warping
    gmm_model: str = "gmm_final.pth"

    # Generation
    generator_model: str = "tom_final.pth"
    discriminator_model: str = "discriminator.pth"
    diffusion_model: str = "ootd_diffusion.safetensors"

    # ControlNet
    controlnet_pose: str = "controlnet_openpose.pth"

    def get_path(self, model_name: str) -> Path:
        return self.base_dir / getattr(self, model_name)


@dataclass
class ParsingConfig:
    """Human Parsing (Segmentation) Configuration"""
    model_type: Literal["schp", "unet", "deeplabv3"] = "schp"
    num_classes: int = 20
    input_size: tuple[int, int] = (512, 512)
    backbone: str = "resnet101"
    pretrained: bool = True

    # Class definitions for ATR dataset
    class_names: list[str] = field(default_factory=lambda: [
        "Background", "Hat", "Hair", "Sunglasses", "Upper-clothes",
        "Skirt", "Pants", "Dress", "Belt", "Left-shoe",
        "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm",
        "Right-arm", "Bag", "Scarf", "Neck", "Socks"
    ])

    # Jeans için kritik sınıflar
    lower_body_classes: list[int] = field(default_factory=lambda: [6, 5, 12, 13])  # pants, skirt, legs


@dataclass
class PoseConfig:
    """Pose Estimation Configuration"""
    model_type: Literal["openpose", "hrnet", "mediapipe"] = "openpose"
    num_keypoints: int = 25  # COCO + foot
    input_size: tuple[int, int] = (368, 368)
    heatmap_sigma: float = 7.0
    paf_sigma: float = 5.0

    # Keypoint definitions
    keypoint_names: list[str] = field(default_factory=lambda: [
        "Nose", "Neck", "RShoulder", "RElbow", "RWrist",
        "LShoulder", "LElbow", "LWrist", "MidHip", "RHip",
        "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
        "REye", "LEye", "REar", "LEar", "LBigToe",
        "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel"
    ])

    # Jeans için kritik noktalar
    critical_keypoints: list[int] = field(default_factory=lambda: [8, 9, 10, 11, 12, 13, 14])  # hip, knees, ankles


@dataclass
class WarpingConfig:
    """Garment Warping (TPS) Configuration"""
    method: Literal["tps", "flow", "dense"] = "tps"
    num_control_points: int = 25  # 5x5 grid
    grid_size: tuple[int, int] = (5, 5)
    regularization: float = 0.0

    # GMM configuration
    gmm_input_channels: int = 22  # person representation
    gmm_feature_channels: int = 256


@dataclass
class GenerationConfig:
    """Image Generation Configuration"""
    method: Literal["gan", "diffusion"] = "diffusion"

    # Output settings
    output_size: tuple[int, int] = (1024, 768)
    output_channels: int = 3

    # GAN settings
    gan_type: Literal["tom", "spade", "pix2pix"] = "tom"
    generator_filters: int = 64
    discriminator_filters: int = 64
    num_res_blocks: int = 9

    # Diffusion settings
    diffusion_steps: int = 50  # DDIM steps for inference
    guidance_scale: float = 2.5
    use_controlnet: bool = True

    # Loss weights
    lambda_l1: float = 1.0
    lambda_perceptual: float = 1.0
    lambda_adversarial: float = 0.1


@dataclass
class InferenceConfig:
    """Inference Optimization Configuration"""
    device: str = "cuda"
    precision: Literal["fp32", "fp16", "int8"] = "fp16"
    use_tensorrt: bool = False
    use_onnx: bool = False
    batch_size: int = 1
    num_workers: int = 4

    # Caching
    cache_enabled: bool = True
    cache_size: int = 1000  # LRU cache size


@dataclass
class OllamaConfig:
    """Ollama Integration for AI Enhancement"""
    enabled: bool = True
    base_url: str = "http://localhost:11434"
    model: str = "llava:13b"  # Vision-Language model

    # Use cases
    quality_check: bool = True  # Check output quality
    style_suggestion: bool = True  # Suggest styling
    size_recommendation: bool = True  # Body measurement estimation


@dataclass
class PipelineConfig:
    """Main Pipeline Configuration"""
    # Sub-configurations
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    warping: WarpingConfig = field(default_factory=WarpingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    model_paths: ModelPaths = field(default_factory=ModelPaths)

    # Pipeline settings
    enable_parsing: bool = True
    enable_pose: bool = True
    enable_warping: bool = True
    enable_generation: bool = True
    enable_refinement: bool = True

    # Category-specific settings
    category: Literal["upper", "lower", "full"] = "lower"  # Jeans = lower

    @classmethod
    def for_jeans(cls) -> "PipelineConfig":
        """Factory method for jeans try-on configuration"""
        config = cls()
        config.category = "lower"
        config.generation.method = "diffusion"  # Best for lower body
        return config

    @classmethod
    def for_upper(cls) -> "PipelineConfig":
        """Factory method for upper body try-on"""
        config = cls()
        config.category = "upper"
        return config


# Default configuration
default_config = PipelineConfig.for_jeans()
