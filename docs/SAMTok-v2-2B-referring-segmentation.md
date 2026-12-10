# SAMTok-v2-2B referring segmentation

[`MSALabPKU/SAMTok-v2-2B`](https://huggingface.co/MSALabPKU/SAMTok-v2-2B) is a pixel-level multimodal LLM (Apache-2.0, public, not gated) built on [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (`Qwen3_5ForConditionalGeneration`, pipeline `image-text-to-text`). The Hub reports 2737.6M parameters. Weights are one ~5.5 GB bfloat16 safetensors shard. Any image object is two discrete tokens (`<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>`), so referring segmentation, dense grounded captioning, region (point / box / mask) understanding, and general VQA share one next-token loop. The shared codec is [`MSALabPKU/SAMTok-v2-Tokenizer`](https://huggingface.co/MSALabPKU/SAMTok-v2-Tokenizer) (Hub 584.2M params, SAM 2.1 Hiera-L, 2×2,048 residual VQ; Hub `model.safetensors` ~2.3 GB). Unused SAM 3 text-encoder tensors in that file are skipped at load; a CPU load in this repo counted ~229M resident parameters (~0.9 GB float32). Family: [SAMTok-v2 collection](https://huggingface.co/collections/MSALabPKU/samtok-v2-6b1752ff172c86ff9f674555). Released 8 Dec 2026.

The card’s evaluation table is the authors’ paper figures. This notebook does not rerun those benches.

## Use cases

- **Name an object and get its pixel mask.** “The cat on the left” (or another referring phrase) becomes a boolean mask you can overlay or cut out. The card’s RES prompt is `Segment one COCO instance: {expression}`.
- **Caption a scene with masks attached to phrases.** Dense grounded captioning writes a description and emits a mask inline after each mentioned object, which is useful when you need both language and a region, not a box file from a separate detector.
- **Ask about a point or box.** Encode a box or click with the tokenizer, decode it to a mask, re-encode that mask, then `Describe the region {tokens} in detail.` The card says box/point tokens should be mask-re-encoded so they match training. The same codec is what turns generated mask tokens back into pixels.
- **A T4-sized open checkpoint** next to [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md) (boxes, points, cutouts) and [VisionPsy2-850M](VisionPsy2-850M-vision.md) / [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md) (image Q&A without a mask codec).

## Not a good fit for

- **The card’s RES / DGC / VQA table as a number you can quote from this notebook.** Those scores are from the paper. This notebook does not reproduce them.
- **Dedicated document OCR / layout as a product.** Use [LightOnOCR](LightOnOCR-3-0.8B-document-ocr.md), [MiniCPM-OCR 1.0](MiniCPM-OCR-1.0-document-ocr.md), or [Granite Vision 5.0 4B](granite-vision-5.0-4b-chart-table-extraction.md).
- **Plain image Q&A without masks.** MiniCPM-V or LFM3-VL if you only need a sentence about the photo.
- **The 9B / 27B checkpoints, or compiling `flash-linear-attention` / `causal-conv1d` / `flash-attn` on a free T4.** Those kernels are optional on the card. Building them on Colab has killed sessions in this repo; the notebook uses Transformers’ PyTorch fallback.
- **The card’s `dtype=torch.bfloat16` on a T4.** A T4 (`sm_75`) has no native bfloat16. This notebook loads the 2B MLLM in **float16**.
- **Training, eval harnesses, or the `verl` submodule.** Inference only needs the GitHub repo plus the SAM 2 submodule.

## Running it on a free Colab T4

Pick a T4 GPU. The [official demo](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2/blob/main/notebooks/demo.ipynb) says a T4 works with **0.8B or 2B**; L4 / A100 are recommended for larger sizes. **The 4B checkpoint may also fit a T4 in float16**, but 2B is the default here for headroom (the tokenizer still sits on the GPU). Clone [Multimedia-Semantic-Analytics-Lab/SAMTok-v2](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2) and install the inference extra **without replacing Colab’s CUDA 12 torch** (`%pip`, not `python -I`; editable install with `--no-deps`). Pin `transformers>=5.14` (`config.json` records 5.14.1; the card asks for `>=5.6`). Do **not** install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. Set `SAM2_BUILD_CUDA=0` so the optional SAM 2 CUDA extension is not built. Load the MLLM in **float16 + SDPA** (`device_map="auto"`, `low_cpu_mem_usage=True`; eager if SDPA refuses Qwen3.5’s hybrid stack). Load the tokenizer with `RegionTokenizer.load(...).to("cuda")` as on the card. First run downloads **~5.5 GB + ~2.3 GB**. Peak VRAM on these short demos is an estimate of **~7–10 GB** (~5.5 GB of 2B float16 weights + ~0.9 GB resident tokenizer + vision tiles / KV) — it has not been measured on a real T4 in this repo. Cap the long image side (this notebook uses 1024 px). Generation follows the card: greedy (`do_sample=False`); RES leaves thinking adaptive; DGC and REGC set `enable_thinking=False`. Decode with `skip_special_tokens=False` so mask tokens survive.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Clone + inference extra (SAM 2 submodule only; Colab torch kept).
- Card Transformers load in **float16** on T4 (`AutoProcessor` + `AutoModelForImageTextToText` + `RegionTokenizer`), SDPA then eager. Prints load time and VRAM used.
- **Referring segmentation:** COCO val `000000039769.jpg` (the card’s sample), `Segment one COCO instance: the cat on the left`, mask overlay with matplotlib.
- **Dense grounded caption:** card DGC prompt, phrase list, masks overlaid.
- **Region question from a box:** card box `[14, 57, 316, 474]`, decode to a mask, re-encode, `Describe the region … in detail.`
- Session `torch.cuda.max_memory_allocated` after deleting the MLLM and tokenizer.

## Links

- Model card: [MSALabPKU/SAMTok-v2-2B](https://huggingface.co/MSALabPKU/SAMTok-v2-2B)
- Tokenizer: [MSALabPKU/SAMTok-v2-Tokenizer](https://huggingface.co/MSALabPKU/SAMTok-v2-Tokenizer)
- Collection: [SAMTok-v2](https://huggingface.co/collections/MSALabPKU/samtok-v2-6b1752ff172c86ff9f674555)
- GitHub: [Multimedia-Semantic-Analytics-Lab/SAMTok-v2](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2)
- Official demo: [notebooks/demo.ipynb](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2/blob/main/notebooks/demo.ipynb)
- Paper: [arXiv:2612.14240](https://arxiv.org/abs/2612.14240)
- Source post: [x.com/_akhaliq](https://x.com/_akhaliq/status/2131042479155593245)
- License: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/SAMTok-v2-2B-referring-segmentation.ipynb`](../colab/SAMTok-v2-2B-referring-segmentation.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/SAMTok-v2-2B-referring-segmentation.ipynb)
- Related: [WeVisOne-VL 2B](WeVisOne-VL-2B-detect-segment.md), [VisionPsy2-850M](VisionPsy2-850M-vision.md), [MiniCPM-V 4.7 1B](MiniCPM-V-4.7-1B-vision.md), [LFM3-VL-2B](LFM3-VL-2B-vision.md), [Mirage tiny vision](Mirage-tiny-vision-structured-extraction.md)
