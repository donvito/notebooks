# VisionPsy2-850M vision

[`qvac/VisionPsy2-850M`](https://huggingface.co/qvac/VisionPsy2-850M) is Tether AI Research (Tether Data, S.A. de C.V.) and QVAC’s ~850M on-device vision-language model (Apache-2.0, public, not gated). The Hub reports 853.0M parameters. It is a fine-tune of [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) (`Qwen3_5ForConditionalGeneration`, pipeline `image-text-to-text`). Hub weights are one BF16 safetensors shard, about 1.7 GB. Load is `AutoProcessor` + `AutoModelForImageTextToText` with no `trust_remote_code`. The official Transformers guide says several images can go in one question. This notebook uses the Transformers path on a free Colab T4, not the [GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF) builds.

## Use cases

- **Local photo questions.** Describe what is in a camera shot (the [announcement](https://x.com/qvac/status/2128489893164925229) names a kitchen counter, a bookshelf, or a street sign) without sending the image to a cloud API. The card’s intended uses include local visual question answering and camera-based assistive perception.
- **Reading text that is already in the picture.** The card lists document and OCR-style work (signs, labels, charts, scanned pages) among the tasks it was evaluated on. This notebook reads a street sign; it is not a dedicated OCR product.
- **Comparing a few photos in one turn.** The [Transformers guide](https://github.com/tether-ai-research/qvac-visionpsy2/blob/main/hf-inference/README.md) says several images can go in one message. Use that for “which of these two photos is X?” rather than a separate embedding model.
- **A small VLM on a T4 or a laptop GPU.** Float16 weights are about 1.7 GB. The card also ships GGUF files for llama.cpp and the QVAC SDK if you want a phone or CPU path instead of this notebook.

## Not a good fit for

- **Safety-critical medical or legal automation without a human.** The card says not to deploy there without oversight.
- **The card’s 26-benchmark table as a number you can quote from this notebook.** Those scores, and the phone TTFT / RAM rows, are the authors’ in-house figures. This notebook does not rerun them.
- **Dedicated document OCR / layout as a product.** Use [LightOnOCR](LightOnOCR-3-0.8B-document-ocr.md), [MiniCPM-OCR 1.0](MiniCPM-OCR-1.0-document-ocr.md), or [Granite Vision 5.0 4B](granite-vision-5.0-4b-chart-table-extraction.md) when the job is receipts, tables, or full pages.
- **The 490M prune, GGUF, vLLM, or the QVAC SDK.** Those are on the card and in [qvac-visionpsy2](https://github.com/tether-ai-research/qvac-visionpsy2). This notebook only loads the 850M Transformers checkpoint.
- **Compiling `flash-linear-attention` / `causal-conv1d` / `flash-attn` on a free T4.** Those kernels are optional. Building them on Colab has killed sessions in this repo; the notebook uses Transformers’ PyTorch fallback.
- **The card’s `dtype=torch.bfloat16` on a T4.** A T4 (`sm_75`) has no native bfloat16. This notebook loads **float16**.

## Running it on a free Colab T4

Pick a T4 GPU. The card requires `transformers>=5.9`, PyTorch ≥ 2.4, and torchvision. **Do not reinstall Colab’s CUDA torch.** Use `%pip` (not `python -I`). Keep Colab’s wheel; install `transformers>=5.9`, `accelerate>=1.0`, and `pillow>=10.0` as on the card / official `hf-inference/requirements.txt`. Do **not** install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. Load **float16 + SDPA** (`device_map="auto"`, `low_cpu_mem_usage=True`) so the 1.7 GB shard is streamed to the GPU instead of sitting in host RAM. First run downloads **~1.7 GB**. Peak VRAM on these short demos is an estimate of **~3.5 GB** (about 1.7 GB of float16 weights plus vision tiles and the KV cache) — it has not been measured on a real T4 in this repo. Cap the long image side (this notebook uses 1024 px). Generation follows the card: greedy (`do_sample=False`), `enable_thinking=False`, `max_new_tokens=256`. Host RAM on free Colab is about 12 GB; do not load the shard onto CPU first.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Transformers load in **float16** on T4 (`AutoProcessor` + `AutoModelForImageTextToText`, `device_map="auto"`, `low_cpu_mem_usage=True`, SDPA then eager). Prints load time and VRAM used.
- **Describe a photo:** the official GitHub `assets/demo.jpg` with the script default prompt.
- **Read a street sign:** Wikimedia Commons `STOP_sign.jpg` with the GitHub example prompt “What does the sign say?”
- **Multi-image comparison:** a kitchen photo and a bookshelf photo in one user message.
- Session `torch.cuda.max_memory_allocated` after `del model` and `torch.cuda.empty_cache()`.

## Links

- Model card: [qvac/VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M)
- Blog: [VisionPsy2: Pushing the Sub-1B Frontier for On-Device VLMs](https://huggingface.co/blog/qvac/visionpsy2-blog)
- GitHub: [tether-ai-research/qvac-visionpsy2](https://github.com/tether-ai-research/qvac-visionpsy2)
- Source post: [x.com/qvac](https://x.com/qvac/status/2128489893164925229)
- GGUF: [qvac/VisionPsy2-850M-GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF)
- License: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/VisionPsy2-850M-vision.ipynb`](../colab/VisionPsy2-850M-vision.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/VisionPsy2-850M-vision.ipynb)
- Related: [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md), [LFM3-VL-2B](LFM3-VL-2B-vision.md), [WeMM-Ecom-2B](WeMM-Ecom-2B-ecommerce-vision.md), [BotPsy-0.8B](BotPsy-0.8B-tool-calling-assistant.md)
