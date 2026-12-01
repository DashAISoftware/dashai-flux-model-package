import re
from pathlib import Path

import pytest

from DashAI.back.converters.hugging_face import pretrained_tool

from dashai_flux_model_package.flux_v1_model import Flux1Dev, Flux1Schnell

README = Path(__file__).resolve().parents[1] / "README.md"
VARIANTS = [Flux1Dev, Flux1Schnell]
DEVICE_DEFAULT = "first detected GPU, else CPU"
DEVICE_CHOICES = "CPU or a detected GPU"


def readme_tables():
    tables = {}
    current = None
    for line in README.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^### .*\(`(\w+)`\)$", line)
        if heading:
            current = tables.setdefault(heading.group(1), [])
        elif line.startswith("## "):
            current = None
        elif current is not None and line.startswith("| `"):
            current.append([cell.strip() for cell in line.strip("|").split("|")])
    return tables


def expected_default(name, prop):
    if name == "device":
        assert prop["placeholder"] == pretrained_tool.DEVICE_PLACEHOLDER
        return DEVICE_DEFAULT
    return str(prop["placeholder"])


def expected_choices(name, prop):
    if name == "device":
        assert prop["enum"] == pretrained_tool.DEVICE_ENUM
        return DEVICE_CHOICES
    if "enum" in prop:
        return ", ".join(f"`{value}`" for value in prop["enum"])
    if "minimum" not in prop:
        return f"any {prop['type']}"
    text = f"{prop['minimum']:g} to {prop['maximum']:g}"
    if "multipleOf" in prop:
        text += f", multiple of {prop['multipleOf']}"
    return text


def test_readme_has_one_parameter_table_per_variant():
    assert sorted(readme_tables()) == sorted(cls.__name__ for cls in VARIANTS)


@pytest.mark.parametrize("model_cls", VARIANTS, ids=lambda cls: cls.__name__)
def test_readme_table_matches_the_schema(model_cls):
    rows = readme_tables()[model_cls.__name__]
    properties = model_cls.get_schema()["properties"]

    assert [row[0].strip("`") for row in rows] == list(properties)
    for cell_name, cell_type, cell_default, cell_choices, meaning in rows:
        name = cell_name.strip("`")
        prop = properties[name]
        assert cell_type == prop["type"]
        assert cell_default.strip("`") == expected_default(name, prop)
        assert cell_choices == expected_choices(name, prop)
        assert meaning
