# Mistral Multimodal Embed 1B (Clipstral) retrieval

[`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) is Mistral’s **1.24B** open-weight dual encoder (codename **Clipstral**, [Apache-2.0](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/main/LICENSE)). It embeds **images, videos, and multilingual text** into one shared **1,024-d** space. Matching text and visuals lie close together, so the same embeddings serve text-to-image and text-to-video search (and the reverse), visual search with an image or video as the query, zero-shot image and video classification, and dataset curation such as deduplication and filtering of mismatched pairs. Hub `model.safetensors` is **2.5 GB**. Load with Transformers `AutoModel` / `AutoTokenizer` / `AutoImageProcessor` and **`trust_remote_code=True`** (custom `mistral_contrastive` code ships with the weights).

## Use cases

- **Text-to-image search** over a photo library when queries may be English or another language the 131k-entry multilingual tokenizer covers. Default image transform is `keep_ratio` at 448 px (native aspect ratio; the card says accuracy stays stable from 224 to 1036 px).
- **Zero-shot image labels** without training a classifier: embed class names (the card’s path averages unnormalized prompt embeddings, then L2-normalizes once) and score photos with cosine similarity times `logit_scale.exp()`.
- **Short clip search** when each video is represented by **16 frames** (the card’s training and evaluation setting). A lightweight 4-layer temporal encoder sits on the per-frame vision transformer.

## Not a good fit for

- **Documents, OCR-heavy pages, or code.** The card’s scope is natural images and videos; those other contents are out of scope for this release.
- **Joint image-plus-text encoding in one forward pass.** Each input is embedded on its own. The card: late fusion is possible (embed separately, then combine, for example by averaging).
- **Long videos as a single clip.** Video training uses clips of up to about one minute, represented by 16 frames. Longer videos likely need more frames or segment-level aggregation.
- **Matching the card’s printed bf16 benchmark table.** The card reports those numbers (37 benchmarks, long-caption suite, XM3600, resolution robustness) from the authors’ protocol. This notebook loads **float16 + SDPA** on a T4 (the card’s GPU snippet is `torch.bfloat16`).
- **A tiny text-only MiniLM / EmbeddingGemma path, or sparse inverted-index search.** See [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md), [EmbeddingNandi-150M](EmbeddingNandi-150M-multilingual-embeddings.md), and [SlideOn](SlideOn-sparse-retrieval.md).
- **Page-image RAG without OCR, or ColBERT-style multi-vector MaxSim.** See [Nemotron Embed visual RAG](Nemotron-3.5-Embed-1B-visual-rag.md), [pplx-embed-v2 late](pplx-embed-v2-late-0.6b-page-search.md), and [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md).

## Running it on a free Colab T4

Pick a T4 GPU. Keep Colab’s CUDA torch **and torchvision** (the custom image processor imports torchvision; do not pip-install it separately). Install the **newest listed card-tested** transformers pin, **`transformers==5.23.0`** (the card lists 4.57 / 5.8 / 5.18 / 5.23; `config.json` records `transformers_version: 5.8.0`), plus **pillow** and **`opencv-python-headless>=4.10`** (default resize uses OpenCV; video frames are decoded with OpenCV). The GitHub example notebook’s Colab install is `"transformers>=4.57"` plus pillow and opencv-python-headless. The install cell restarts the session so Colab’s preimported transformers is replaced. Load `AutoModel.from_pretrained("mistralai/mistral-multimodal-embed-1B", trust_remote_code=True, dtype=torch.float16)` — T4 has no native bfloat16. Do not install `flash-attn` or `xformers`. First run downloads **~2.5 GB**. Peak VRAM is printed in the notebook; that is not a measured Colab number in this doc. Expected T4 use is a few GB over the 2.5 GB weights (16×224 px video is the heavier demo), well inside ~15 GB.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Transformers load in **float16** (`trust_remote_code=True`).
- Text-to-image cosine ranking over three public GitHub sample photos, including one French query.
- Zero-shot image classification with a small CLIP-style prompt ensemble and `logit_scale.exp()`.
- Text-to-video ranking of one short public clip (`video_02.mp4`, 16 frames at 224 px).
- Session `torch.cuda.max_memory_allocated` after cleanup.

## Links

- Model card: [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)
- GitHub: [mistralai/mistral-multimodal-embed](https://github.com/mistralai/mistral-multimodal-embed)
- Blog: [mistral.ai/news/mistral-multimodal-embed](https://mistral.ai/news/mistral-multimodal-embed)
- Paper: [Clipstral on AlphaXiv](https://www.alphaxiv.org/abs/2611.clipstral-mistral-multimodal-embed-1b)
- Source post: [x.com/MistralAI](https://x.com/MistralAI/status/2127405079850271079)
- License: [Apache-2.0](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/main/LICENSE)
- Notebook: [`colab/Mistral-Multimodal-Embed-1B-clipstral-retrieval.ipynb`](../colab/Mistral-Multimodal-Embed-1B-clipstral-retrieval.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Mistral-Multimodal-Embed-1B-clipstral-retrieval.ipynb)
- Related: [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md), [FRIDA-Embeddings-V2-2B](FRIDA-Embeddings-V2-2B-retrieval.md), [EmbeddingNandi-150M](EmbeddingNandi-150M-multilingual-embeddings.md), [Nemotron Embed visual RAG](Nemotron-3.5-Embed-1B-visual-rag.md), [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md)
