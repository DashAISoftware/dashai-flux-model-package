from typing import Any, List, Optional

from kink import di

from DashAI.back.core.schema_fields import (
    enum_field,
    float_field,
    int_field,
    schema_field,
    string_field,
)
from DashAI.back.core.schema_fields.base_schema import BaseSchema
from DashAI.back.dependencies.downloads.downloadable import (
    HFDownloadableMixin,
    HFPretrainedDownloadMixin,
    ProgressReporter,
)
from DashAI.back.models.hugging_face.diffusion_memory import (
    GpuMemoryModeField,
    place_pipeline,
)
from DashAI.back.models.text_to_image_generation_model import (
    TextToImageGenerationTaskModel,
)
from DashAI.back.models.utils import DEVICE_ENUM, DEVICE_PLACEHOLDER, DEVICE_TO_IDX


class FluxV1Schema(BaseSchema):
    """Schema for Flux v1 model."""

    negative_prompt: Optional[
        schema_field(
            string_field(),
            placeholder="",
            description="Text prompt for elements to avoid in the image.",
        )
    ]

    num_inference_steps: schema_field(
        int_field(ge=1),
        placeholder=15,
        description=(
            "Number of denoising steps. Higher usually leads to better quality but "
            "slower inference."
        ),
    )

    guidance_scale: schema_field(
        float_field(ge=0.0),
        placeholder=3.5,
        description=(
            "How strongly the model follows the prompt. Higher = closer to prompt, "
            "but may reduce image quality."
        ),
    )

    device: schema_field(
        enum_field(enum=DEVICE_ENUM),
        placeholder=DEVICE_PLACEHOLDER,
        description="Device for generation. Use GPU if available.",
    )

    seed: schema_field(
        int_field(),
        placeholder=-1,
        description=(
            "Random seed for reproducibility. Use negative value for random seed."
        ),
    )

    width: schema_field(
        int_field(ge=64, le=2048),
        placeholder=512,
        description="Width of the generated image. Must be a multiple of 8.",
    )

    height: schema_field(
        int_field(ge=64, le=2048),
        placeholder=512,
        description="Height of the generated image. Must be a multiple of 8.",
    )

    num_images_per_prompt: schema_field(
        int_field(ge=1),
        placeholder=1,
        description="Number of images to generate per prompt.",
    )

    gpu_memory_mode: GpuMemoryModeField = "auto"


class Flux1GenerationModel(HFPretrainedDownloadMixin, TextToImageGenerationTaskModel):
    """Shared FLUX.1 text to image logic; each subclass fixes one checkpoint."""

    SCHEMA = FluxV1Schema
    REQUIRED_CREDENTIALS = ["HuggingFaceCredential"]
    HF_IGNORE_PATTERNS = [
        *HFDownloadableMixin.HF_IGNORE_PATTERNS,
        "flux1-*.safetensors",
        "ae.safetensors",
        "*.jpg",
        "*.jpeg",
    ]
    MAX_SEQUENCE_LENGTH: int = 512

    @classmethod
    def apply_credentials(cls) -> None:
        """Push every required credential into its SDK."""
        registry = di["component_registry"]
        for name in cls.REQUIRED_CREDENTIALS:
            registry[name]["class"]().apply()

    @classmethod
    def download(cls, report: Optional[ProgressReporter] = None) -> None:
        """Apply the Hugging Face credential, then download the checkpoint.

        Parameters
        ----------
        report : ProgressReporter, optional
            Progress callback forwarded to the mixin.
        """
        cls.apply_credentials()
        super().download(report)

    def __init__(self, **kwargs: Any) -> None:
        """Load the pipeline from the component folder or the Hub.

        Parameters
        ----------
        **kwargs
            Values validated against the schema.
        """
        import torch
        from diffusers import FluxPipeline

        kwargs = self.validate_and_transform(kwargs)
        device_index = DEVICE_TO_IDX.get(kwargs["device"], -1)
        self.device = f"cuda:{device_index}" if device_index >= 0 else "cpu"
        source = self._pretrained_source(None)
        if source == self.MODEL_NAME:
            self.apply_credentials()
        pipeline = FluxPipeline.from_pretrained(
            source,
            torch_dtype=torch.bfloat16 if device_index >= 0 else torch.float32,
        )
        self.pipeline = place_pipeline(
            pipeline, self.device, kwargs["gpu_memory_mode"]
        )
        self.negative_prompt = kwargs.get("negative_prompt")
        self.num_inference_steps = kwargs["num_inference_steps"]
        self.guidance_scale = kwargs["guidance_scale"]
        self.width = kwargs["width"]
        self.height = kwargs["height"]
        self.num_images_per_prompt = kwargs["num_images_per_prompt"]
        self.seed = kwargs["seed"]

    def generate(self, input: str) -> List[Any]:
        """Generate images for a prompt.

        Parameters
        ----------
        input : str
            Text prompt.

        Returns
        -------
        List[Any]
            Generated PIL images.
        """
        import torch

        generator = None
        if self.seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
        output = self.pipeline(
            prompt=input,
            negative_prompt=self.negative_prompt,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            width=self.width,
            height=self.height,
            num_images_per_prompt=self.num_images_per_prompt,
            max_sequence_length=self.MAX_SEQUENCE_LENGTH,
            generator=generator,
        )
        return output.images


class Flux1Dev(Flux1GenerationModel):
    """FLUX.1 [dev] checkpoint from Black Forest Labs."""

    MODEL_NAME: str = "black-forest-labs/FLUX.1-dev"
    DOWNLOAD_SIZE_BYTES: int = 33746408518
    DISPLAY_NAME: str = "FLUX.1 [dev]"
    DESCRIPTION: str = (
        "FLUX.1 [dev] by Black Forest Labs, a 12B rectified flow transformer "
        "distilled for guidance, for high quality text to image generation. "
        "Gated on Hugging Face: accept the license on the model page and add a "
        "HuggingFace credential before downloading. Non commercial license. "
        "Download of about 33.7 GB."
    )


class Flux1Schnell(Flux1GenerationModel):
    """FLUX.1 [schnell] checkpoint from Black Forest Labs."""

    MODEL_NAME: str = "black-forest-labs/FLUX.1-schnell"
    DOWNLOAD_SIZE_BYTES: int = 33725928647
    MAX_SEQUENCE_LENGTH: int = 256
    DISPLAY_NAME: str = "FLUX.1 [schnell]"
    DESCRIPTION: str = (
        "FLUX.1 [schnell] by Black Forest Labs, a 12B rectified flow transformer "
        "distilled to generate images in 1 to 4 steps. Gated on Hugging Face: "
        "accept the terms on the model page and add a HuggingFace credential "
        "before downloading. Apache 2.0 license. Download of about 33.7 GB."
    )
