# WeMM-Ecom-2B e-commerce vision

[`tencent/WeMM-Ecom-2B`](https://huggingface.co/tencent/WeMM-Ecom-2B) is WeChat Vision (Tencent)’s dense 2B checkpoint in the WeMM-Ecom family ([Apache-2.0](https://huggingface.co/tencent/WeMM-Ecom-2B/blob/main/LICENSE)). It is a Chinese–English bilingual multimodal model built on [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (`Qwen3_5ForConditionalGeneration`, `model_type` `qwen3_5`, ~2.2B parameters). Hub weight files are BF16 safetensors, **~4.4 GB**. Inputs: text, image, multi-image, and video. Context window: 262,144 tokens. Load is `AutoProcessor` + `AutoModelForImageTextToText` with no `trust_remote_code` on the card. Hybrid thinking: `enable_thinking=False` (Instruct; temp 0.7, top_p 0.8) or `True` (Thinking; temp 1.0, top_p 0.95), plus `top_k=20`, `min_p=0.0`, `repetition_penalty=1.0`. Family: 0.8B, 2B, 4B, 9B dense and 35B-A3B MoE; FP8, GPTQ, and GGUF variants exist. This notebook uses the 2B BF16 card loaded as **float16**.

The card claims it beats Qwen3.5-2B by 10.59 points and LFM3-VL-2B by 6.16 points on average e-commerce score (28 e-commerce benchmarks across eight scenarios: product attributes, moderation, OCR, retrieval, grounding, reasoning, public e-commerce benchmarks, product knowledge). Those are the card’s figures, not a measurement from this notebook.

## Use cases

- **Catalog attribute extraction.** Turn a product photo into structured fields (brand, category, color, material, visible text) for listing intake. The card’s Instruct mode is the default for a direct reply; its structured-output sampling profile is what the notebook uses for JSON.
- **Duplicate / variant listing detection.** Pass two listing photos in one turn (`type: "image"` twice, then text) and ask whether they are the same SKU, a color/style variant, or different products.
- **Listing compliance pre-screening.** Flag *visible* packaging or listing issues for a human to review (missing net content, unreadable claims). Do not auto-reject from this model alone.
- **Packaging text reading.** Read net weight / volume and other label text that is clearly on the pack. The card lists OCR among the eight e-commerce scenarios and recommends Thinking mode for OCR / entity recognition.
- **Product Q&A** on a listing image when you need a short answer in English or Chinese, not a dedicated OCR product.

## Not a good fit for

- **High-stakes moderation decisions without human review.** The card includes moderation as a benchmark scenario; that is not a licence to take a shop down or block a seller from a T4 demo.
- **General chat.** Use a general instruct model. This checkpoint is the e-commerce VLM in the WeMM-Ecom family.
- **Long video at full resolution on a T4.** The card supports video (`num_frames=16` in the Transformers example). This notebook stays on still images so 15 GB VRAM is enough.
- **Tasks that need the 9B or 35B-A3B quality.** The family goes up to [`WeMM-Ecom-9B`](https://huggingface.co/tencent/WeMM-Ecom-9B) and [`WeMM-Ecom-35B-A3B`](https://huggingface.co/tencent/WeMM-Ecom-35B-A3B). This notebook only loads 2B.
- **The card’s `dtype=torch.bfloat16` on a T4.** A T4 (`sm_75`) has no native bfloat16. This notebook loads **float16**. If fp16 output is empty or garbage, fall back to bfloat16 (emulated) and document that you did.

## Running it on a free Colab T4

Pick a T4 GPU. The card install is `pip install -U "transformers>=5.2.0" accelerate torch torchvision pillow`. **Do not reinstall Colab’s CUDA torch.** Use `%pip` (not `python -I`). Keep Colab’s wheel; install `transformers>=5.2.0`, `accelerate`, `pillow`, and `jinja2>=3.1.6`. Do **not** install `flash-attn`, `flash-linear-attention`, or `causal-conv1d` — Qwen3.5 linear-attention layers use the Transformers PyTorch fallback (same choice as other Qwen3.5 T4 notebooks in this repo). Load **float16 + SDPA** (`device_map="auto"`). First run downloads **~4.4 GB**. Expected VRAM is about **5–6 GB** in fp16 for short image prompts (estimate from the shard size, not a measured Colab run). Cap the long image side (this notebook uses 1024 px) and pass the card’s 64–1280 visual-token budget; the processor default `longest_edge` is 16,777,216. Keep `max_new_tokens` at 256–512. Peak VRAM is printed at the end; it has **not** been measured on a real T4 in this repo. To try the next dense size, swap `MODEL_ID` to [`tencent/WeMM-Ecom-4B`](https://huggingface.co/tencent/WeMM-Ecom-4B) (~9 GB in fp16 — tight on 15 GB). Quantized 2B siblings: [FP8](https://huggingface.co/tencent/WeMM-Ecom-2B-FP8), [GPTQ](https://huggingface.co/tencent/WeMM-Ecom-2B-GPTQ), [GGUF](https://huggingface.co/tencent/WeMM-Ecom-2B-GGUF).

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Transformers load in **float16** on T4 (`AutoProcessor` + `AutoModelForImageTextToText`, `device_map="auto"`, SDPA then eager). Prints load time and VRAM used.
- **Product attributes:** JSON (brand / category / color / material / visible text) from a public-domain Converse All Star photo.
- **Multi-image SKU compare:** the Converse pair vs a red All Star listing photo (same product line / variant check).
- **Packaging OCR:** net content and label text from an Italian 50 cl Coca-Cola can, with `enable_thinking=True` once.
- Session `torch.cuda.max_memory_allocated` after `del model` and `torch.cuda.empty_cache()`.

## Links

- Model card: [tencent/WeMM-Ecom-2B](https://huggingface.co/tencent/WeMM-Ecom-2B)
- GitHub: [Tencent/WeMM-Ecom](https://github.com/Tencent/WeMM-Ecom)
- Technical report: [arXiv:2611.30662](https://arxiv.org/abs/2611.30662)
- Source post: [x.com/Weixin_WeChat](https://x.com/Weixin_WeChat/status/2125417330008285216)
- Collection: [tencent/wemm-ecom](https://huggingface.co/collections/tencent/wemm-ecom)
- License: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/WeMM-Ecom-2B-ecommerce-vision.ipynb`](../colab/WeMM-Ecom-2B-ecommerce-vision.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/WeMM-Ecom-2B-ecommerce-vision.ipynb)
- Related: [WeMM-Video-2B](WeMM-Video-2B-audio-visual-video-understanding.md), [WePocketModel 1.0 4B](WePocketModel-4B-embed-vqa-decisions.md), [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md), [LFM3-VL-2B](LFM3-VL-2B-vision.md)
