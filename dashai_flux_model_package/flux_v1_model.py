from typing import Any, List, Optional

from kink import di

from DashAI.back.converters.hugging_face.pretrained_tool import (
    device_field,
    torch_device,
)
from DashAI.back.core.schema_fields import (
    float_field,
    int_field,
    schema_field,
)
from DashAI.back.core.schema_fields.base_schema import BaseSchema
from DashAI.back.core.utils import MultilingualString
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

WIDTH = MultilingualString(en="Width", es="Ancho", pt="Largura", de="Breite", zh="宽度")
HEIGHT = MultilingualString(en="Height", es="Altura", pt="Altura", de="Höhe", zh="高度")


def steps_field(default: int):
    return schema_field(
        int_field(ge=1, le=100),
        placeholder=default,
        description=(
            "Number of denoising steps. More steps refine the image but take longer."
        ),
        alias=MultilingualString(
            en="Inference steps",
            es="Pasos de inferencia",
            pt="Etapas de inferência",
            de="Inferenzschritte",
            zh="推理步数",
        ),
    )


def guidance_field(default: float):
    return schema_field(
        float_field(ge=0.0, le=20.0),
        placeholder=default,
        description="How strongly the image follows the prompt.",
        alias=MultilingualString(
            en="Guidance scale",
            es="Escala de guía",
            pt="Escala de orientação",
            de="Führungsskala",
            zh="引导缩放值",
        ),
    )


def size_field(default: int, label: MultilingualString):
    return schema_field(
        int_field(ge=256, le=2048, multiple_of=16),
        placeholder=default,
        description=f"{label.en} of the generated image in pixels, a multiple of 16.",
        alias=label,
    )


def images_field():
    return schema_field(
        int_field(ge=1, le=4),
        placeholder=1,
        description="Number of images generated for each prompt.",
        alias=MultilingualString(
            en="Images per prompt",
            es="Imágenes por prompt",
            pt="Imagens por prompt",
            de="Bilder pro Prompt",
            zh="每提示词图像数",
        ),
    )


def seed_field():
    return schema_field(
        int_field(),
        placeholder=-1,
        description=(
            "Seed for reproducible images. A negative value draws a new seed on "
            "every run."
        ),
        alias=MultilingualString(
            en="Seed", es="Semilla", pt="Semente", de="Seed", zh="随机种子"
        ),
    )


class Flux1DevSchema(BaseSchema):
    """Parameters of FLUX.1 [dev] with the defaults of its model card."""

    num_inference_steps: steps_field(50)
    guidance_scale: guidance_field(3.5)
    width: size_field(1024, WIDTH)
    height: size_field(1024, HEIGHT)
    num_images_per_prompt: images_field()
    seed: seed_field()
    device: device_field()
    gpu_memory_mode: GpuMemoryModeField = "auto"


class Flux1SchnellSchema(BaseSchema):
    """Parameters of FLUX.1 [schnell] with the defaults of its model card."""

    num_inference_steps: steps_field(4)
    guidance_scale: guidance_field(0.0)
    width: size_field(1024, WIDTH)
    height: size_field(1024, HEIGHT)
    num_images_per_prompt: images_field()
    seed: seed_field()
    device: device_field()
    gpu_memory_mode: GpuMemoryModeField = "auto"


class Flux1GenerationModel(HFPretrainedDownloadMixin, TextToImageGenerationTaskModel):
    """Shared FLUX.1 text to image logic; each subclass fixes one checkpoint."""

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
            Values validated against the variant schema.
        """
        import torch
        from diffusers import FluxPipeline

        kwargs = self.validate_and_transform(kwargs)
        self.device = torch_device(kwargs["device"])
        source = self._pretrained_source(None)
        if source == self.MODEL_NAME:
            self.apply_credentials()
        pipeline = FluxPipeline.from_pretrained(
            source,
            torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
        )
        self.pipeline = place_pipeline(pipeline, self.device, kwargs["gpu_memory_mode"])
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

    SCHEMA = Flux1DevSchema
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

    SCHEMA = Flux1SchnellSchema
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
