# FLUX.1 for DashAI

This plugin adds the FLUX.1 text to image models from Black Forest Labs to DashAI, one component per checkpoint. DashAI downloads the weights into its own data folder and reads the Hugging Face token from its credentials; once downloaded, each model is ready to use in a generative session.

## Included models

| Component | Display name | Checkpoint | Download size | Hugging Face access |
| --- | --- | --- | --- | --- |
| `Flux1Dev` | FLUX.1 [dev] | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 33.7 GB | gated |
| `Flux1Schnell` | FLUX.1 [schnell] | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | 33.7 GB | gated |

FLUX.1 [dev] is distilled for guidance and gives the higher quality. FLUX.1 [schnell] is distilled to generate an image in 1 to 4 steps.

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

The prompt is the session input. The maximum prompt length is fixed per model (512 tokens for FLUX.1 [dev], 256 for FLUX.1 [schnell]) as in the model cards.

### FLUX.1 [dev] (`Flux1Dev`)

| Name | Description | Default | Allowed range |
| --- | --- | --- | --- |
| `num_inference_steps` | Number of denoising steps. More steps refine the image but take longer. | 50 | 1 to 100 |
| `guidance_scale` | How strongly the image follows the prompt. | 3.5 | 0 to 20 |
| `width` | Width of the generated image in pixels. | 1024 | 256 to 2048, multiple of 16 |
| `height` | Height of the generated image in pixels. | 1024 | 256 to 2048, multiple of 16 |
| `num_images_per_prompt` | Number of images generated for each prompt. | 1 | 1 to 4 |
| `seed` | Seed for reproducible images. A negative value draws a new seed on every run. | -1 | any integer |
| `device` | Device the model runs on. A GPU is much faster than the CPU. | first detected GPU, else CPU | CPU or a detected GPU |
| `gpu_memory_mode` | How much of the model is kept on the GPU. | `auto` | `auto`, `full`, `model`, `sequential` |

### FLUX.1 [schnell] (`Flux1Schnell`)

| Name | Description | Default | Allowed range |
| --- | --- | --- | --- |
| `num_inference_steps` | Number of denoising steps. More steps refine the image but take longer. | 4 | 1 to 100 |
| `guidance_scale` | How strongly the image follows the prompt. | 0.0 | 0 to 20 |
| `width` | Width of the generated image in pixels. | 1024 | 256 to 2048, multiple of 16 |
| `height` | Height of the generated image in pixels. | 1024 | 256 to 2048, multiple of 16 |
| `num_images_per_prompt` | Number of images generated for each prompt. | 1 | 1 to 4 |
| `seed` | Seed for reproducible images. A negative value draws a new seed on every run. | -1 | any integer |
| `device` | Device the model runs on. A GPU is much faster than the CPU. | first detected GPU, else CPU | CPU or a detected GPU |
| `gpu_memory_mode` | How much of the model is kept on the GPU. | `auto` | `auto`, `full`, `model`, `sequential` |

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

## License

The plugin code is released under the MIT license, see LICENSE.

The model weights have their own licenses:

- FLUX.1 [dev]: [FLUX.1 [dev] Non Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)
- FLUX.1 [schnell]: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
