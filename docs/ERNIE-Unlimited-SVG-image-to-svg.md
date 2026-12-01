# ERNIE Unlimited SVG image to SVG

[`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) is Baidu ERNIE’s MIT image-to-SVG model (`UnlimitedSVGForCausalLM`). The Hub reports **3.34B** total parameters; the card says the MoE activates **~0.5B** per token. This notebook redraws a logo, an icon, and a floor plan as layered SVG via the official Transformers `infer()` path.

## Use cases

- **Logo and icon vectorization** from a PNG/JPEG into editable layered SVG.
- **Floor plans, CAD, blueprints, and complex page layouts** as structured SVG rather than a flat trace.
- **The official `infer()` API** (`prompt="<image> SVG:"`, 2048×2048 global pad, `crop_mode=False`) rather than a third-party serving stack.

## Not a good fit for

- **vLLM serving.** Out of scope; that is the card’s other recipe.
- **The card’s BF16-on-Ampere+ recipe.** This notebook uses float16 on a T4.
- **Pixel-perfect CAD CAM export.** Treat the SVG as a starting draft and check it in a vector editor.
- **Document OCR as markdown.** Use [Unlimited-OCR-2](Unlimited-OCR-2-document-ocr.md).

## Running it on a free Colab T4

Pick a T4 GPU. Float16 + SDPA then eager + official `infer()`. About 6.7 GB of weights. The card pads every image to 2048×2048 with no tiles. Peak VRAM is printed in the notebook; that is not a measured Colab number here. Expect roughly the 6.7 GB shard plus vision activations and a long-horizon KV cache, inside ~15 GB if generate does not balloon.

## What the notebook demos

- Official Space mountain-badge icon → SVG.
- Baidu / ERNIE wordmark (RGBA) → SVG.
- Wikimedia Commons sample floor plan → SVG.

## Links

- Model card: [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
- GitHub: [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)
- Blog: [unlimited-svg.github.io](https://unlimited-svg.github.io/)
- Demo: [Hugging Face Space](https://huggingface.co/spaces/baidu/Unlimited-SVG)
- Announcement: [x.com/Baidu_Inc](https://x.com/Baidu_Inc/status/2127594465800204412)
- Notebook: [`colab/ERNIE-Unlimited-SVG-image-to-svg.ipynb`](../colab/ERNIE-Unlimited-SVG-image-to-svg.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/ERNIE-Unlimited-SVG-image-to-svg.ipynb)
- Related: [Unlimited-OCR-2](Unlimited-OCR-2-document-ocr.md), [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md), [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md)
