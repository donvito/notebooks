# BEN3 background removal

[`PramaLLC/BEN3`](https://huggingface.co/PramaLLC/BEN3) is Prama LLC / BackgroundErase’s BEN3 (Background Erase Network): a MIT, public, ungated PyTorch model for image and video background removal. Hub weights are one `ben3.pth` file, about 465 MB. The encoder is a DINOv3 ViT-B/16 built from config (Meta’s backbone is not downloaded separately). The decoder is DPT-style and emits three mask hypotheses; a learned score head picks one. Default inference size is 1024×1024. Outputs are an RGBA foreground and an 8-bit alpha mask. The public GitHub / Hub repo is the open multi-hypothesis generator only. The commercial fusion network (MHFNet) is not included.

## Use cases

- **Cut a subject out of a product or pet photo.** The card’s intended uses include e-commerce imagery, foreground extraction, and compositing. This notebook takes a public cat photo and returns a transparent PNG plus a grayscale mask.
- **Drop the cutout onto a solid studio color.** Once you have the RGBA foreground, paste it onto green, white, or any RGB triple. That is CPU compositing, not a second model.
- **A short batch of stills.** `inference` accepts a list of PIL images and returns lists of foregrounds and masks. Use that for a handful of SKU shots, not a full catalog crawl on a free T4.
- **A few seconds of video with a solid backing color.** `segment_video` writes a composited MP4 (`rgb_value=(255, 255, 255)` on the card) or a transparent WebM. Colab already has ffmpeg. Keep the clip short; every frame still runs at 1024×1024.

## Not a good fit for

- **Quoting the card’s DIS5K / DIS-TE table as a score for this checkpoint.** Those rows (weighted F 0.905, MAE 0.026, and the rest) are for **MHFNet**, the fusion network that is **not** in the public release. The card says so in the benchmark section.
- **The commercial API, web demo, or on-device licensed model.** Those include MHFNet. This notebook only loads `PramaLLC/BEN3` from the Hub.
- **Open-vocabulary “find this object and cut it out.”** BEN3 is salient / dichotomous foreground vs background, not a referring segmenter. Use [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md) when you need to name the thing.
- **A tiny on-device structured scene record.** Use [Mirage](Mirage-tiny-vision-structured-extraction.md) for boxes, OCR, and masks from one ~22 MB file.
- **`torch.compile` or FlashAttention 2 on a free T4.** This notebook leaves compile off. A T4 has no FlashAttention 2.

## Running it on a free Colab T4

Pick a T4 GPU. The card installs `pip install git+https://github.com/PramaLLC/BEN3.git`. **Do not reinstall Colab’s CUDA torch.** Use `%pip` (not `python -I`) and `--no-deps` for the GitHub package. Install **`transformers>=4.56.0,<5`**, the same pin as the [official Space](https://huggingface.co/spaces/PramaLLC/BEN3/blob/main/requirements.txt). `DINOv3ViTConfig` needs 4.56+. Transformers 5.x nests DINOv3 layers at `encoder.model.layer`; `ben3.pth` stores them at `encoder.layer`, so a strict load fails. Keep Colab’s NumPy, Pillow, and OpenCV. The notebook also remaps those prefixes at load time if a 5.x module is still imported.

The `ben3` package defaults to **`use_fp16=True`** (float16 weights and CUDA autocast). It does **not** require bfloat16. A T4 (`sm_75`) has no native bfloat16; float16 is the path this notebook uses. First run downloads **~465 MB**. Peak VRAM on these short 1024 px demos is an estimate of **~2–4 GB** (about 0.5 GB of float16 weights plus activations) — it has not been measured on a real T4 in this repo. Video frames are still inferred at 1024×1024; this notebook’s optional clip uses `batch=2` instead of the card’s `batch=8`.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card loader `BEN3.from_pretrained("PramaLLC/BEN3", device="cuda")` with `use_fp16=True`. Prints load time and VRAM used.
- **Single image:** Hugging Face `pipeline-cat-chonk.jpeg` → input, mask, transparent foreground on a checkerboard.
- **Solid-color replacement:** the same cutout on green and on white.
- **Batch of two:** the cat plus the Transformers-guide `car.jpg`.
- **Optional video:** a 2-second, 320 px trim of the public `football.mp4` used elsewhere in this repo, composited onto white.
- Session `torch.cuda.max_memory_allocated` after `del model` and `torch.cuda.empty_cache()`.

## Links

- Model card: [PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3)
- GitHub: [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3)
- Paper: [MHFNet (arXiv:2611.38399)](https://arxiv.org/abs/2611.38399)
- Demo Space: [PramaLLC/BEN3](https://huggingface.co/spaces/PramaLLC/BEN3)
- Source post: [x.com/cocktailpeanut](https://x.com/cocktailpeanut/status/2128272082421043437)
- License: [MIT](https://opensource.org/licenses/MIT)
- Notebook: [`colab/BEN3-background-removal.ipynb`](../colab/BEN3-background-removal.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/BEN3-background-removal.ipynb)
- Related: [WeVisOne-VL 2B detect and cut out](WeVisOne-VL-2B-detect-segment.md), [Mirage tiny vision](Mirage-tiny-vision-structured-extraction.md), [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md)
