from importlib.metadata import entry_points

import pytest

from DashAI.back.credentials.huggingface_credential import HuggingFaceCredential
from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.tasks.text_to_image_generation_task import TextToImageGenerationTask

from dashai_flux_model_package.flux_v1_model import Flux1Dev, Flux1Schnell

VARIANTS = {"Flux1Dev": Flux1Dev, "Flux1Schnell": Flux1Schnell}


def _plugin_entry_points():
    return [
        point
        for point in entry_points(group="dashai.plugins")
        if point.value.startswith("dashai_flux_model_package.")
    ]


def test_entry_points_are_exactly_the_variants():
    names = [point.name for point in _plugin_entry_points()]

    assert sorted(names) == sorted(VARIANTS)


def test_each_entry_point_loads_its_class():
    for point in _plugin_entry_points():
        assert point.load() is VARIANTS[point.name]


def test_dashai_discovers_the_plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    from DashAI.back.plugins.utils import get_available_plugins

    names = [plugin.__name__ for plugin in get_available_plugins()]

    for name in VARIANTS:
        assert names.count(name) == 1
    assert "Flux1GenerationModel" not in names


def test_startup_discovery_lists_each_variant_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    from DashAI.back.initial_components import get_initial_components

    names = [component.__name__ for component in get_initial_components()]

    for name in VARIANTS:
        assert names.count(name) == 1
    assert "Flux1GenerationModel" not in names
    assert "FluxV1Model" not in names


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_registers_as_a_gated_downloadable_generative_model(name, components_root):
    registry = ComponentRegistry(
        initial_components=[
            TextToImageGenerationTask,
            HuggingFaceCredential,
            *VARIANTS.values(),
        ]
    )

    entry = registry[name]
    related = {component["name"] for component in registry.get_related_components(name)}

    assert entry["type"] == "GenerativeModel"
    assert "TextToImageGenerationTask" in related
    assert entry["metadata"]["requires_download"] is True
    assert entry["required_credentials"] == ["HuggingFaceCredential"]
