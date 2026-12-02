import diffusers
import pytest
import torch
from pydantic import ValidationError

from DashAI.back.converters.hugging_face import pretrained_tool
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

from dashai_flux_model_package import flux_v1_model
from dashai_flux_model_package.flux_v1_model import Flux1Dev, Flux1Schnell

CASES = [
    (Flux1Dev, "black-forest-labs/FLUX.1-dev", "FLUX.1-dev", 50, 3.5, 512),
    (Flux1Schnell, "black-forest-labs/FLUX.1-schnell", "FLUX.1-schnell", 4, 0.0, 256),
]


@pytest.fixture
def fake_flux(monkeypatch, fake_pipeline):
    loaded = []
    placed = []

    def from_pretrained(source, **kwargs):
        loaded.append((source, kwargs))
        return fake_pipeline

    def place(pipeline, device, mode):
        placed.append((device, mode))
        return pipeline

    monkeypatch.setattr(diffusers.FluxPipeline, "from_pretrained", from_pretrained)
    monkeypatch.setattr(flux_v1_model, "place_pipeline", place)
    return loaded, placed, fake_pipeline


@pytest.mark.parametrize(
    ("model_cls", "repo_id", "leaf", "steps", "guidance", "length"), CASES
)
def test_missing_download_loads_from_the_hub_with_the_credential(
    model_cls,
    repo_id,
    leaf,
    steps,
    guidance,
    length,
    components_root,
    fake_credentials,
    fake_flux,
):
    loaded, placed, _ = fake_flux

    model_cls(**{**schema_placeholder_defaults(model_cls), "device": "CPU"})

    assert loaded[0][0] == repo_id
    assert fake_credentials == ["HuggingFaceCredential"]


@pytest.mark.parametrize(
    ("model_cls", "repo_id", "leaf", "steps", "guidance", "length"), CASES
)
def test_local_download_loads_without_credentials(
    model_cls,
    repo_id,
    leaf,
    steps,
    guidance,
    length,
    components_root,
    fake_credentials,
    fake_flux,
):
    loaded, placed, pipeline = fake_flux
    local = components_root / model_cls.__name__ / leaf
    local.mkdir(parents=True)
    (local / "model_index.json").write_text("{}")

    model = model_cls(**{**schema_placeholder_defaults(model_cls), "device": "CPU"})

    assert loaded[0][0] == str(local)
    assert loaded[0][1] == {"torch_dtype": torch.float32}
    assert placed == [("cpu", "auto")]
    assert fake_credentials == []
    assert model.generate("a cat") == ["image"]
    call = pipeline.calls[0]
    assert call["prompt"] == "a cat"
    assert call["num_inference_steps"] == steps
    assert call["guidance_scale"] == guidance
    assert call["width"] == 1024
    assert call["height"] == 1024
    assert call["num_images_per_prompt"] == 1
    assert call["max_sequence_length"] == length
    assert call["generator"] is None
    assert set(call) == {
        "prompt",
        "num_inference_steps",
        "guidance_scale",
        "width",
        "height",
        "num_images_per_prompt",
        "max_sequence_length",
        "generator",
    }


def test_gpu_loads_in_bfloat16_and_passes_the_memory_mode(
    monkeypatch, components_root, fake_credentials, fake_flux
):
    loaded, placed, _ = fake_flux
    params = schema_placeholder_defaults(Flux1Dev)
    monkeypatch.setattr(pretrained_tool, "DEVICE_TO_IDX", {params["device"]: 1})
    params["gpu_memory_mode"] = "sequential"

    model = Flux1Dev(**params)

    assert model.device == "cuda:1"
    assert loaded[0][1] == {"torch_dtype": torch.bfloat16}
    assert placed == [("cuda:1", "sequential")]


def test_seed_zero_builds_a_generator(components_root, fake_credentials, fake_flux):
    _, _, pipeline = fake_flux
    params = schema_placeholder_defaults(Flux1Schnell)
    params["seed"] = 0

    Flux1Schnell(**params).generate("a cat")

    generator = pipeline.calls[0]["generator"]
    assert isinstance(generator, torch.Generator)
    assert generator.initial_seed() == 0


def test_negative_seed_draws_a_new_one(components_root, fake_credentials, fake_flux):
    _, _, pipeline = fake_flux
    params = schema_placeholder_defaults(Flux1Schnell)
    params["seed"] = -1

    Flux1Schnell(**params).generate("a cat")

    assert pipeline.calls[0]["generator"] is None


def test_invalid_parameters_fail_before_loading(
    components_root, fake_credentials, fake_flux
):
    loaded, _, _ = fake_flux
    params = schema_placeholder_defaults(Flux1Dev)
    params["width"] = 1000

    with pytest.raises(ValidationError):
        Flux1Dev(**params)

    assert loaded == []
    assert fake_credentials == []
