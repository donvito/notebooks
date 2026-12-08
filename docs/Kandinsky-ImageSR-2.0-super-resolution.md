# Kandinsky ImageSR 2.0 super-resolution

[`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) is Kandinsky Lab's MIT-licensed image super-resolution bundle (~4B params). One Diffusers transformer does native-resolution enhancement (×1) and ×2/×4 upscaling. The Hub transformer is BF16 with baked zero-text conditioning and visual modulation (7.39 GiB on disk); the bundled VAE is the Apache-2.0 FLUX.1-schnell `AutoencoderKL` (~168 MB). Load it with `KandinskyImageSRPipeline.from_pretrained` from the [`kandinsky-image-sr`](https://github.com/kandinskylab/kandinsky-image-sr) runtime (this notebook uses the card's 1.1.1 wheel). Related builds: [GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF), [INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot), [W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot).

## Use cases

- **Sharpen a photo without changing its size.** `upscale_factor=1` restores the same pixel grid (the card's native-resolution path). Use it when the file is already the size you want but looks soft.
- **2× a small phone or web photo.** `upscale_factor=2` with `creativity=4` (the documented default). Lower creativity (0–3) if you need to keep fine text; higher (5–8) allows more invented detail.
- **4× a small crop** when you only need a region larger, not a full 4K frame. The pipeline always runs **1024-pixel output tiles** with 25% overlap and Hanning blends; a small crop is still one tile.
- **An open MIT checkpoint** you can run from Python without ComfyUI. The transformer and pipeline are MIT; the VAE keeps the FLUX.1-schnell Apache-2.0 licence.

## Not a good fit for

- **Video.** That is [Kandinsky 6.0 Video Super-Resolution](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers), a different repo.
- **Quoting the card's H100 times as Colab figures.** Those medians (for example 0.327 s / 2.86 s / 7.96 s eager at ×1/×2/×4 on a 1024×1024 input, and 9.35 GiB compiled ×4 VRAM) are from an H100 80 GB with optional compile and FlashAttention-3. This notebook does not rerun that table.
- **A full 1024→4096 ×4 on a free T4.** The authors' eager BF16 ×4 peak on H100 was **11.22 GiB**. A T4 has ~15 GB; keep the input small so you stay on one 1024-px tile.
- **The GGUF, INT8 ConvRot, W4A8, TorchAO FP8, or ComfyUI loaders.** GGUF/INT8 still compute in bfloat16 in the published Python loaders. TorchAO FP8 needs compute capability 8.9+. This notebook loads the public Diffusers BF16 bundle in **float16**.
- **FlashAttention-2/3 or `torch.compile`.** The default attention backend is PyTorch SDPA. T4 cannot run FlashAttention-2; FlashAttention-3 is a Hopper path. Compilation is an H100 optimisation in the authors' docs.

## Running it on a free Colab T4

Pick a T4 GPU. The [card](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) install is:

```bash
pip install "kandinsky-image-sr @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/main/python/kandinsky_image_sr-1.1.1-py3-none-any.whl"
```

**Do not reinstall Colab's CUDA torch or torchvision.** The wheel lists `torch>=2.6`; install the wheel with `--no-deps`, then `diffusers>=0.41.0`, `transformers>=5.20,<6`, `accelerate`, and `huggingface-hub>=1.32,<2` as on the wheel. Use `%pip` (not `python -I`).

The card loads `dtype=torch.bfloat16`. A T4 (`sm_75`) has **no native bfloat16**. The Hub checkpoint sets `baked_visual_modulation: true`; runtime 1.1.1 then requires an **active CUDA autocast** (`torch.is_autocast_enabled("cuda")` and dtype bf16) in `KandinskyImageSRBakedTransformer3DModel.forward`. `torch.autocast("cuda", dtype=torch.bfloat16)` is disabled on Turing, so the pipeline's own `_autocast(model_dtype)` would fail that check. This notebook patches the check to accept **float16**, forces `_autocast` to enter **float16** on any CUDA call (so a disabled bf16 or `nullcontext` inner context cannot turn autocast off), forces `_model_dtype` to **float16** so `hidden_states` are half-precision, wraps each `pipe(...)` call in `torch.autocast("cuda", dtype=torch.float16)`, recasts leftover bf16 tensors, and keeps attention on **PyTorch SDPA**. Load with `low_cpu_mem_usage=True` and `device_map="cuda"` so the 7.39 GiB transformer is not fully built in the ~12.7 GB host RAM first. Tiling is built in (`tile_size=1024`, `overlap=0.25`). First run downloads about **8 GB** (transformer 7.9 GB file + VAE 168 MB). Peak VRAM has **not** been measured on a real T4 in this repo; the authors' eager BF16 ×4 figure of 11.22 GiB on H100 is the closest published number — expect **~11–13 GB** here. `creativity` is an integer `0..8` (default 4); do not pass it together with `one_step_t`.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card wheel install without replacing torch, plus the T4 float16 autocast patches (baked check, pipeline `_autocast` always fp16 on CUDA, `_model_dtype` forced to float16) and `torch.autocast("cuda", dtype=torch.float16)` around each demo.
- Load `KandinskyImageSRPipeline` in float16 from `kandinskylab/Kandinsky-ImageSR-2.0`.
- A public low-res photo: ×1 enhance, ×2 upscale, ×4 of a small crop. Matplotlib before/after (bicubic vs ImageSR when the scale is not 1). Optional upload.
- Wall-clock time and `torch.cuda.max_memory_allocated` after each call, then cleanup.

## Links

- Model card: [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
- Runtime: [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr)
- Demo: [Kandinsky-ImageSR-2.0-Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-ImageSR-2.0-Demo)
- GGUF Q8_0: [kandinskylab/Kandinsky-ImageSR-2.0-GGUF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF)
- INT8 ConvRot: [kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot)
- Source post: [x.com/shimis_88](https://x.com/shimis_88/status/2129741738856317314)
- Licence: [MIT](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (transformer and pipeline); VAE is Apache-2.0 FLUX.1-schnell
- Notebook: [`colab/Kandinsky-ImageSR-2.0-super-resolution.ipynb`](../colab/Kandinsky-ImageSR-2.0-super-resolution.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Kandinsky-ImageSR-2.0-super-resolution.ipynb)
- Related: [Jeveration](Jeveration-single-pass-image-generation.md), [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md), [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md), [VisionPsy2-850M](VisionPsy2-850M-vision.md)
