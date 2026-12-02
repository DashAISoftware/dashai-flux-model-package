import pytest
from pydantic import ValidationError

from DashAI.back.converters.hugging_face.pretrained_tool import device_field
from DashAI.back.core.schema_fields.base_schema import BaseSchema
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

from dashai_flux_model_package.flux_v1_model import Flux1Dev, Flux1Schnell

FIELDS = [
    "num_inference_steps",
    "guidance_scale",
    "width",
    "height",
    "num_images_per_prompt",
    "seed",
    "device",
    "gpu_memory_mode",
]

DEFAULTS = {
    Flux1Dev: {
        "num_inference_steps": 50,
        "guidance_scale": 3.5,
        "width": 1024,
        "height": 1024,
        "num_images_per_prompt": 1,
        "seed": -1,
        "gpu_memory_mode": "auto",
    },
    Flux1Schnell: {
        "num_inference_steps": 4,
        "guidance_scale": 0.0,
        "width": 1024,
        "height": 1024,
        "num_images_per_prompt": 1,
        "seed": -1,
        "gpu_memory_mode": "auto",
    },
}

OUT_OF_BOUNDS = [
    ("num_inference_steps", 0),
    ("num_inference_steps", 101),
    ("guidance_scale", -0.5),
    ("guidance_scale", 20.5),
    ("width", 240),
    ("width", 2064),
    ("width", 1000),
    ("height", 240),
    ("height", 2064),
    ("height", 1000),
    ("num_images_per_prompt", 0),
    ("num_images_per_prompt", 5),
    ("gpu_memory_mode", "half"),
]

VARIANTS = sorted(DEFAULTS, key=lambda cls: cls.__name__)

LABELS = {
    "num_inference_steps": "Inference steps",
    "guidance_scale": "Guidance scale",
    "width": "Width",
    "height": "Height",
    "num_images_per_prompt": "Images per prompt",
    "seed": "Seed",
    "device": "Device",
    "gpu_memory_mode": "GPU memory mode",
}

TRANSLATIONS = {
    "num_inference_steps": (
        "Inference steps",
        "Pasos de inferencia",
        "Etapas de inferência",
        "Inferenzschritte",
        "推理步数",
    ),
    "guidance_scale": (
        "Guidance scale",
        "Escala de guía",
        "Escala de orientação",
        "Führungsskala",
        "引导缩放值",
    ),
    "width": ("Width", "Ancho", "Largura", "Breite", "宽度"),
    "height": ("Height", "Altura", "Altura", "Höhe", "高度"),
    "num_images_per_prompt": (
        "Images per prompt",
        "Imágenes por prompt",
        "Imagens por prompt",
        "Bilder pro Prompt",
        "每提示词图像数",
    ),
    "seed": ("Seed", "Semilla", "Semente", "Seed", "随机种子"),
}


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_schema_lists_the_fields_in_order(model_cls):
    properties = model_cls.get_schema()["properties"]

    assert list(properties) == FIELDS
    assert "model_name" not in properties
    assert "huggingface_key" not in properties
    assert "negative_prompt" not in properties


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_placeholders_follow_the_model_card(model_cls):
    defaults = schema_placeholder_defaults(model_cls)

    for name, value in DEFAULTS[model_cls].items():
        assert defaults[name] == value


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_form_labels_keep_the_aliases(model_cls):
    properties = model_cls.get_schema()["properties"]

    assert {name: prop["title"].en for name, prop in properties.items()} == LABELS
    for name, prop in properties.items():
        title = prop["title"]
        assert all([title.es, title.pt, title.de, title.zh]), name


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_form_labels_match_the_other_image_plugins(model_cls):
    properties = model_cls.get_schema()["properties"]

    for name, labels in TRANSLATIONS.items():
        title = properties[name]["title"]
        assert (title.en, title.es, title.pt, title.de, title.zh) == labels, name


class DeviceOnly(BaseSchema):
    device: device_field()


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_device_is_the_shared_dashai_field(model_cls):
    expected = DeviceOnly.model_json_schema()["properties"]["device"]

    assert model_cls.SCHEMA.model_json_schema()["properties"]["device"] == expected


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_placeholders_validate(model_cls):
    model_cls.SCHEMA.model_validate(schema_placeholder_defaults(model_cls))


@pytest.mark.parametrize("model_cls", VARIANTS)
@pytest.mark.parametrize(("name", "value"), OUT_OF_BOUNDS)
def test_values_past_the_bounds_are_rejected(model_cls, name, value):
    params = schema_placeholder_defaults(model_cls)
    params[name] = value

    with pytest.raises(ValidationError):
        model_cls.SCHEMA.model_validate(params)


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_bounds_are_inclusive(model_cls):
    params = schema_placeholder_defaults(model_cls)
    params.update(
        num_inference_steps=100,
        guidance_scale=20.0,
        width=256,
        height=2048,
        num_images_per_prompt=4,
    )

    model_cls.SCHEMA.model_validate(params)
