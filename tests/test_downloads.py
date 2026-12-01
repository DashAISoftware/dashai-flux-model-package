from unittest import mock

import pytest
from huggingface_hub.utils import filter_repo_objects

from DashAI.back.dependencies.downloads import downloadable
from DashAI.back.dependencies.downloads.downloadable import (
    HFDownloadableMixin,
    HFPretrainedDownloadMixin,
)

from dashai_flux_model_package.flux_v1_model import (
    Flux1Dev,
    Flux1GenerationModel,
    Flux1Schnell,
)

CASES = [
    (Flux1Dev, "black-forest-labs/FLUX.1-dev", "FLUX.1-dev", 33746408518),
    (Flux1Schnell, "black-forest-labs/FLUX.1-schnell", "FLUX.1-schnell", 33725928647),
]

KEPT = [
    "model_index.json",
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder_2/model-00001-of-00002.safetensors",
    "tokenizer_2/spiece.model",
]

DROPPED = [
    "flux1-dev.safetensors",
    "flux1-schnell.safetensors",
    "ae.safetensors",
    "dev_grid.jpg",
    "schnell_grid.jpeg",
]


@pytest.mark.parametrize(("model_cls", "repo_id", "leaf", "size"), CASES)
def test_declares_its_checkpoint_download(model_cls, repo_id, leaf, size):
    assert issubclass(model_cls, HFPretrainedDownloadMixin)
    assert model_cls.REQUIRES_DOWNLOAD is True
    assert model_cls.MODEL_NAME == repo_id
    assert model_cls.hf_repos() == [(repo_id, "model")]
    assert model_cls.DOWNLOAD_SIZE_BYTES == size


def test_base_declares_no_repos():
    assert Flux1GenerationModel.hf_repos() == []


@pytest.mark.parametrize(("model_cls", "repo_id", "leaf", "size"), CASES)
def test_metadata_flags_the_download(model_cls, repo_id, leaf, size):
    metadata = model_cls.get_metadata()

    assert metadata["requires_download"] is True
    assert metadata["download_size_bytes"] == size


@pytest.mark.parametrize(("model_cls", "repo_id", "leaf", "size"), CASES)
def test_downloaded_once_the_repo_folder_has_files(
    model_cls, repo_id, leaf, size, components_root
):
    assert model_cls.component_dir() == components_root / model_cls.__name__
    assert model_cls.is_downloaded() is False

    local = components_root / model_cls.__name__ / leaf
    local.mkdir(parents=True)
    assert model_cls.is_downloaded() is False

    (local / "model_index.json").write_text("{}")
    assert model_cls.is_downloaded() is True


def test_ignore_patterns_extend_the_mixin_defaults():
    patterns = Flux1Dev.HF_IGNORE_PATTERNS

    assert patterns[: len(HFDownloadableMixin.HF_IGNORE_PATTERNS)] == (
        HFDownloadableMixin.HF_IGNORE_PATTERNS
    )
    assert Flux1Schnell.HF_IGNORE_PATTERNS == patterns


def test_ignore_patterns_keep_the_diffusers_layout_only():
    kept = list(
        filter_repo_objects(KEPT + DROPPED, ignore_patterns=Flux1Dev.HF_IGNORE_PATTERNS)
    )

    assert kept == KEPT


@pytest.mark.parametrize(("model_cls", "repo_id", "leaf", "size"), CASES)
def test_download_applies_the_credential_before_fetching(
    model_cls, repo_id, leaf, size, components_root, fake_credentials
):
    def fetch(**kwargs):
        fake_credentials.append(kwargs["repo_id"])

    with mock.patch.object(
        downloadable, "snapshot_download", side_effect=fetch
    ) as snapshot:
        model_cls.download()

    assert fake_credentials == ["HuggingFaceCredential", repo_id]
    kwargs = snapshot.call_args.kwargs
    assert kwargs["repo_type"] == "model"
    assert kwargs["local_dir"] == str(components_root / model_cls.__name__ / leaf)
    assert kwargs["ignore_patterns"] == model_cls.HF_IGNORE_PATTERNS
    assert "flux1-*.safetensors" in kwargs["ignore_patterns"]
    assert "*.onnx" in kwargs["ignore_patterns"]
