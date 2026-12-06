# Molmo3 4B vision, pointing, and 3D

[`allenai/Molmo3-4B`](https://huggingface.co/allenai/Molmo3-4B) is Ai2’s 4B Molmo3 vision-language model ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)): public, not gated, Hub pipeline `image-text-to-text`. It is initialized from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [SigLIP 2 so400m](https://huggingface.co/google/siglip2-so400m-patch14-384). Hub reports **4,876,182,016** parameters. Weights on the Hub are **fp32** (four shards, about **20 GB** on disk). Pointing and segmentation use dedicated heads (`generate(..., return_dict_in_generate=True)` → `out.grounding`), not coordinates written as text. Inference needs `trust_remote_code=True`. This notebook only loads the 4B checkpoint; [`Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) is out of scope.

The [card](https://huggingface.co/allenai/Molmo3-4B) reports 83.6 δ1.25 on Depth-Eval, 86.4 F1 on PixMo-Points2, and 2.3 MegaDepth camera-FoV error. Those are the card’s figures, not a measurement from this notebook.

## Use cases

- **Image description and spatial QA** on a still photo when you need an open 4B VLM rather than a closed API. The card’s general path is ordinary captioning and questions about relative position, distance, and size.
- **Pointing / grounding smoke tests.** Ask for an object in free-form English and draw the returned pixel coordinates (`x`, `y` on the original image). The heads also support segmentation masks (COCO RLE via `processor.rle_to_mask`) if you change the prompt to the card’s “Segment …” example.
- **Depth at a named object.** The card’s 3D path returns `points_3d` with `depth` in meters (negative means unmeasurable). That is a check of geometric perception, not a replacement for a calibrated depth camera.
- **A T4-sized Apache-2.0 spatial VLM** next to [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md) (open-vocab boxes and cutouts) and [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md) (general image Q&A). Molmo3-4B is the one with metric depth and 3D boxes in the same checkpoint.

## Not a good fit for

- **Video, multi-image, or 24-crop evaluation on a free T4.** The card supports video (up to 2 fps / 128 frames; needs `torchcodec` or PyAV) and multi-image. Official evaluations often use 24 crops. This notebook stays on one still image and the processor default of 8 crops.
- **Coding, tool use, computer use, or predicting robot actions.** Out of scope on the card. For a visual web agent from the same lab, see [MolmoWeb2 4B](molmoweb2-4b-web-agent.md).
- **The 8B checkpoint, or the card’s “at least 16 GB” bf16 `.cuda()` load, on a free T4.** Host RAM is also too small for a full fp32 CPU copy (~20 GB).
- **Surveillance, tracking people without consent, or controlling physical systems without a human in the loop.** The card’s Misuse section lists those uses. Some third-party training sources are academic / non-commercial research only — read the card before a commercial deployment.
- **Calibrated metrology.** Indoor scenes tend to work better than unusual lenses or panoramas (card Factors). Depth here is a model estimate.

## Running it on a free Colab T4

Pick a T4 GPU. The card install is `pip install torch torchvision "transformers>=5.2" numpy pillow` (tested with transformers **5.5.3** and PyTorch 2.11). This notebook **pins `transformers==5.5.3`**: unpinned `>=5.2` pulled 5.24.0 on Colab, and `apply_chat_template(tokenize=True)` dropped `pixel_values` so generate raised `points in the prompt need an image or video`. **Do not reinstall Colab’s CUDA torch or torchvision** (`processing_molmo3.py` imports `torchvision.transforms`). Use `%pip` (not `python -I`). Also install unpinned `accelerate` for `device_map` and `jinja2>=3.1.6`. Do **not** install `flash-attn`: the card says the LLM does not support flash attention because image tokens attend bidirectionally. Load **float16 + SDPA** (eager if SDPA fails) with `trust_remote_code=True`, `device_map={"": "cuda"}`, and `low_cpu_mem_usage=True`. First run downloads about **20 GB** of fp32 shards; VRAM after the float16 cast is about **10 GB** of weights. Keep `max_crops=8`. Generate formats the chat, then calls `processor(prompt, images=...)` so `pixel_values` / `token_pooling` / `patch_pos_ids` reach `model.generate`. Card generate is greedy (`do_sample=False`). Sample images are the card’s scikit-image v0.19.3 URLs. A Colab T4 caption run peaked at **9.96 GB**. Hub `modeling_molmo3.py` then overflows float16 in `resolve_grounding` (`SMALL_VALUE = -1000000` written with `row.fill_`; multi-index assigns of the same constant also raise). The notebook monkeypatches `SMALL_VALUE` to `torch.finfo(torch.float16).min` and wraps that method so those writes happen on a float32 logits copy; **weights stay float16**. Do not reload the full model in fp32.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM) and float16 / SDPA selection.
- Pin transformers **5.5.3** (card-tested) and generate via `processor(prompt, images=...)`.
- Load Molmo3-4B (float16, SDPA then eager, shards streamed to GPU) and patch Hub `SMALL_VALUE` / `resolve_grounding` so pointing works in float16.
- Image description of `astronaut.png`.
- Pointing at the cat’s eyes on `chelsea.png`, with points drawn on the photo.
- Depth question on the spoon in `coffee.png` (`points_3d`), with depth labels when returned.
- Session peak VRAM after `del model` and `torch.cuda.empty_cache()`.

## Links

- Model card: [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B)
- Source post: [x.com/allen_ai](https://x.com/allen_ai/status/2128523607835807865)
- Blog: [allenai.org/blog/molmo3](https://allenai.org/blog/molmo3)
- Paper: [allenai.org/papers/molmo3](https://allenai.org/papers/molmo3)
- Code: [github.com/allenai/molmo3](https://github.com/allenai/molmo3)
- Collection: [allenai/molmo3](https://huggingface.co/collections/allenai/molmo3)
- Space: [hugging-apps/molmo3-4b](https://huggingface.co/spaces/hugging-apps/molmo3-4b)
- Notebook: [`colab/Molmo3-4B-vision-grounding.ipynb`](../colab/Molmo3-4B-vision-grounding.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Molmo3-4B-vision-grounding.ipynb)
- Related: [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md), [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md), [LFM3-VL-2B](LFM3-VL-2B-vision.md), [MolmoWeb2 4B](molmoweb2-4b-web-agent.md)
