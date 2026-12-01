# FLUX.1 for DashAI

This plugin adds the FLUX.1 [dev] and FLUX.1 [schnell] text to image models from Black Forest Labs to DashAI, one component per checkpoint: `Flux1Dev` and `Flux1Schnell`. FLUX.1 [dev] gives the higher image quality, and FLUX.1 [schnell] generates an image in 1 to 4 steps. DashAI downloads the weights into its own data folder and reads the Hugging Face token from its credentials; once downloaded, each model is ready to use in a generative session.

## Included models

| Component | Display name | Checkpoint | Download size | Hugging Face access |
| --- | --- | --- | --- | --- |
| `Flux1Dev` | FLUX.1 [dev] | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 33.7 GB | gated |
| `Flux1Schnell` | FLUX.1 [schnell] | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | 33.7 GB | gated |

## Requirements

- DashAI 0.11.0 or newer.
- About 34 GB of free disk space for each model you download.
- A GPU. The weights take about 34 GB in bfloat16. With about 39 GB of free VRAM the whole model stays on the GPU; with about 28 GB free DashAI moves one part at a time to the GPU (model offload); with less it streams the weights layer by layer (sequential offload), which is slow but runs on 8 to 12 GB cards.
- System RAM that can hold the offloaded weights, about 34 GB.
- The `gpu_memory_mode` parameter defaults to `auto`, which measures free VRAM when the model loads and offloads when it is short. FLUX.1 [dev] at 50 steps is slow under sequential offload; FLUX.1 [schnell] at 4 steps is the practical choice on small GPUs.
- On CPU the weights load in float32, about twice the size in RAM, and generation is very slow.

## Installation

Install the plugin from the Plugins page in DashAI, or install it into the Python environment that runs DashAI and restart DashAI:

```
pip install dashai_flux_model_package
```

## Downloading the weights

Each model card in DashAI has a download control that does the same as `POST /api/v1/component/<Name>/download`, for example `POST /api/v1/component/Flux1Dev/download`. The files go to `<DashAI data folder>/components/<ClassName>/`, for example `~/.DashAI/components/Flux1Dev/FLUX.1-dev/`. The same control deletes them. A session cannot start until the model is downloaded.

The download keeps only the files the diffusers pipeline reads: `model_index.json`, `scheduler`, `text_encoder`, `text_encoder_2`, `tokenizer`, `tokenizer_2`, `transformer` and `vae`. The original single file checkpoint, the separate autoencoder file and the sample images are skipped.

## Hugging Face access

Both checkpoints are gated on Hugging Face.

1. Sign in to Hugging Face and accept the license on the page of each gated model: [FLUX.1 [dev]](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.1 [schnell]](https://huggingface.co/black-forest-labs/FLUX.1-schnell).
2. Create a read token in your Hugging Face settings.
3. In DashAI, open the credentials dialog and add the token under HuggingFace (the same as `POST /api/v1/credential/HuggingFaceCredential/auth` with body `{"key": "<token>"}`).

DashAI applies the token before downloading. A downloaded model loads from its local folder without the token or network access.

## Parameters

Each component has its own schema with the defaults of its model card. The prompt is the session input; the maximum prompt length is fixed per model (512 tokens for FLUX.1 [dev], 256 for FLUX.1 [schnell]) as in the model cards.

### FLUX.1 [dev] (`Flux1Dev`)

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `num_inference_steps` | integer | 50 | 1 to 100 | Number of denoising steps. More steps refine the image but take longer. |
| `guidance_scale` | number | 3.5 | 0 to 20 | How strongly the image follows the prompt. |
| `width` | integer | 1024 | 256 to 2048, multiple of 16 | Width of the generated image in pixels. |
| `height` | integer | 1024 | 256 to 2048, multiple of 16 | Height of the generated image in pixels. |
| `num_images_per_prompt` | integer | 1 | 1 to 4 | Number of images generated for each prompt. |
| `seed` | integer | -1 | any integer | Seed for reproducible images. A negative value draws a new seed on every run. |
| `device` | string | first detected GPU, else CPU | CPU or a detected GPU | Device the model runs on. A GPU is much faster than the CPU. |
| `gpu_memory_mode` | string | `auto` | `auto`, `full`, `model`, `sequential` | How much of the model is kept on the GPU; `auto` picks the fastest option that fits in free VRAM. |

### FLUX.1 [schnell] (`Flux1Schnell`)

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `num_inference_steps` | integer | 4 | 1 to 100 | Number of denoising steps. More steps refine the image but take longer. |
| `guidance_scale` | number | 0.0 | 0 to 20 | How strongly the image follows the prompt. |
| `width` | integer | 1024 | 256 to 2048, multiple of 16 | Width of the generated image in pixels. |
| `height` | integer | 1024 | 256 to 2048, multiple of 16 | Height of the generated image in pixels. |
| `num_images_per_prompt` | integer | 1 | 1 to 4 | Number of images generated for each prompt. |
| `seed` | integer | -1 | any integer | Seed for reproducible images. A negative value draws a new seed on every run. |
| `device` | string | first detected GPU, else CPU | CPU or a detected GPU | Device the model runs on. A GPU is much faster than the CPU. |
| `gpu_memory_mode` | string | `auto` | `auto`, `full`, `model`, `sequential` | How much of the model is kept on the GPU; `auto` picks the fastest option that fits in free VRAM. |

## Upgrading from 0.0.x

- The single `FluxV1Model` class and its `model_name` field are replaced by `Flux1Dev` and `Flux1Schnell`, one class per checkpoint. The `huggingface_key` and `negative_prompt` fields are removed (the FLUX pipeline does not apply a negative prompt).
- Sessions created with `FluxV1Model` cannot be reopened. Create a new session with the matching model.
- New sessions start from the model card defaults: FLUX.1 [dev] 50 steps, guidance 3.5, 1024 x 1024; FLUX.1 [schnell] 4 steps, guidance 0, 1024 x 1024 (0.0.x used 15 steps, guidance 3.5, 512 x 512).
- A seed of 0 is now a fixed seed; only negative seeds draw a new one.
- Add your Hugging Face token as a DashAI credential (see Hugging Face access) instead of a model parameter.
- Older versions loaded the weights from the global Hugging Face cache. Those copies under `~/.cache/huggingface/hub` are no longer used and can be deleted.

## Development

Run the tests and build the package from the plugin repository in its own virtual environment, never in DashAI's (Windows commands shown):

```
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
uv build
```

The tests never download weights or build a real pipeline.

## References

Model cards and code:

- Black Forest Labs. FLUX.1 [dev] model card. Hugging Face, 2024. https://huggingface.co/black-forest-labs/FLUX.1-dev
- Black Forest Labs. FLUX.1 [schnell] model card. Hugging Face, 2024. https://huggingface.co/black-forest-labs/FLUX.1-schnell
- Black Forest Labs. FLUX, the official inference repository of the FLUX.1 models. GitHub, 2024. https://github.com/black-forest-labs/flux
- Black Forest Labs. Announcing Black Forest Labs. Blog post linked from both model cards, 1 August 2024. https://blackforestlabs.ai/announcing-black-forest-labs/

Papers:

- Black Forest Labs, Stephen Batifol, Andreas Blattmann, et al. FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space. arXiv:2506.15742, 2025. https://arxiv.org/abs/2506.15742 (cited by the official repository; its section 2 describes FLUX.1)
- Patrick Esser, Sumith Kulal, Andreas Blattmann, et al. Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235, 2024. https://proceedings.mlr.press/v235/esser24a.html (the rectified flow transformer that FLUX.1 builds on)
- Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser and Björn Ommer. High-Resolution Image Synthesis With Latent Diffusion Models. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html (the latent space training that FLUX.1 follows)
- Axel Sauer, Frederic Boesel, Tim Dockhorn, Andreas Blattmann, Patrick Esser and Robin Rombach. Fast High-Resolution Image Synthesis with Latent Adversarial Diffusion Distillation. arXiv:2403.12015, 2024. https://arxiv.org/abs/2403.12015 (the distillation named on the FLUX.1 [schnell] card)

### BibTeX

FLUX repository, from its README:

```bibtex
@misc{flux2024,
    author={Black Forest Labs},
    title={FLUX},
    year={2024},
    howpublished={\url{https://github.com/black-forest-labs/flux}},
}
```

FLUX.1 Kontext, from arXiv:

```bibtex
@misc{labs2025flux1kontextflowmatching,
      title={FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space},
      author={Black Forest Labs and Stephen Batifol and Andreas Blattmann and Frederic Boesel and Saksham Consul and Cyril Diagne and Tim Dockhorn and Jack English and Zion English and Patrick Esser and Sumith Kulal and Kyle Lacey and Yam Levi and Cheng Li and Dominik Lorenz and Jonas Müller and Dustin Podell and Robin Rombach and Harry Saini and Axel Sauer and Luke Smith},
      year={2025},
      eprint={2506.15742},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2506.15742},
}
```

Scaling Rectified Flow Transformers, from PMLR:

```bibtex
@InProceedings{pmlr-v235-esser24a,
  title = 	 {Scaling Rectified Flow Transformers for High-Resolution Image Synthesis},
  author =       {Esser, Patrick and Kulal, Sumith and Blattmann, Andreas and Entezari, Rahim and M\"{u}ller, Jonas and Saini, Harry and Levi, Yam and Lorenz, Dominik and Sauer, Axel and Boesel, Frederic and Podell, Dustin and Dockhorn, Tim and English, Zion and Rombach, Robin},
  booktitle = 	 {Proceedings of the 41st International Conference on Machine Learning},
  pages = 	 {12606--12633},
  year = 	 {2024},
  editor = 	 {Salakhutdinov, Ruslan and Kolter, Zico and Heller, Katherine and Weller, Adrian and Oliver, Nuria and Scarlett, Jonathan and Berkenkamp, Felix},
  volume = 	 {235},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {21--27 Jul},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v235/main/assets/esser24a/esser24a.pdf},
  url = 	 {https://proceedings.mlr.press/v235/esser24a.html},
  abstract = 	 {Diffusion models create data from noise by inverting the forward paths of data towards noise and have emerged as a powerful generative modeling technique for high-dimensional, perceptual data such as images and videos. Rectified flow is a recent generative model formulation that connects data and noise in a straight line. Despite its better theoretical properties and conceptual simplicity, it is not yet decisively established as standard practice. In this work, we improve existing noise sampling techniques for training rectified flow models by biasing them towards perceptually relevant scales. Through a large-scale study, we demonstrate the superior performance of this approach compared to established diffusion formulations for high-resolution text-to-image synthesis. Additionally, we present a novel transformer-based architecture for text-to-image generation that uses separate weights for the two modalities and enables a bidirectional flow of information between image and text tokens, improving text comprehension, typography, and human preference ratings. We demonstrate that this architecture follows predictable scaling trends and correlates lower validation loss to improved text-to-image synthesis as measured by various metrics and human evaluations. Our largest models outperform state-of-the-art models. Stability AI is considering making experimental data, code, and model weights publicly available.}
}
```

Latent Diffusion Models, from CVF Open Access:

```bibtex
@InProceedings{Rombach_2022_CVPR,
    author    = {Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj\"orn},
    title     = {High-Resolution Image Synthesis With Latent Diffusion Models},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {10684-10695}
}
```

Latent Adversarial Diffusion Distillation, from arXiv:

```bibtex
@misc{sauer2024fasthighresolutionimagesynthesis,
      title={Fast High-Resolution Image Synthesis with Latent Adversarial Diffusion Distillation},
      author={Axel Sauer and Frederic Boesel and Tim Dockhorn and Andreas Blattmann and Patrick Esser and Robin Rombach},
      year={2024},
      eprint={2403.12015},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2403.12015},
}
```

## License

The plugin code is released under the MIT license, see LICENSE.

The model weights have their own licenses:

- FLUX.1 [dev]: [FLUX.1 [dev] Non Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)
- FLUX.1 [schnell]: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

Dependencies whose license differs from MIT:

- diffusers: [Apache License 2.0](https://github.com/huggingface/diffusers/blob/main/LICENSE)
- PyTorch: [BSD 3 Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE); its wheels on PyPI also declare the licenses of bundled third party components.
