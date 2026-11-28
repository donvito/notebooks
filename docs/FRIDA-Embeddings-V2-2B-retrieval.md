# FRIDA-Embeddings-V2-2B retrieval

[`ai-forever/FRIDA-Embeddings-V2-2B`](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B) is Sber’s 2B embedding model ([MIT](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B/blob/main/LICENSE)), fine-tuned from [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B). One forward pass produces a 2,048-d dense vector and 128-d token vectors, so you can run dense search, late-interaction MaxSim, or two-stage `mixed_{k}` retrieval. Languages on the card are **English and Russian**. Modalities: text, code, and images (training mix includes visual documents). This notebook uses the card’s **Sentence Transformers** path (`sentence-transformers[image]==6.3.0`), not vLLM or SGLang.

A sibling checkpoint, [`ai-forever/FRIDA-Decisions-V2-1.8B`](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B), is a typed-decision model (not an embedder) and is not loaded here.

## Use cases

- **English or Russian passage search** when you want one MIT checkpoint that returns a dense vector *and* token vectors in a single pass (`encode_query` / `encode_document`, titled passages as `title: {title} | text: {text}`).
- **Two-stage retrieval** on a small corpus: take the top *k* dense hits, then rerank them with MaxSim on the token vectors (the card’s `mixed_{k}` setup). The Hub file [`mixed_search.py`](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B/blob/main/mixed_search.py) is the disk-backed version of that loop.
- **Image-only document pages** without an OCR step: pass a PIL image to `encode_document` with no extra text instruction, as the card’s joint-embeddings snippet does.

## Not a good fit for

- **vLLM or SGLang serving on a free T4.** Those paths (`Qwen35JointEmbedding`, `task: plugin`, binary FRIDA responses) are on the card for Linux + a supported accelerator, not this Sentence Transformers notebook.
- **Matching the card’s printed nDCG tables.** Those are the authors’ numbers. This notebook loads **float16 + SDPA** on a T4 (checkpoint dtype is bfloat16).
- **Optional Qwen3.5 kernels.** `causal-conv1d` and `flash-linear-attention` are optional on the card; this notebook does not install them.
- **Fixed-budget k-means token pooling (32 / 64 / 128 / 256 / 512 vectors per document) or a 32,768-token document window.** Both are documented on the card; this notebook keeps the default 4,096-token window and unpooled token vectors.
- **A tiny dense MiniLM / EmbeddingGemma path, or sparse inverted-index search.** See [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md), [AIBackends MiniLM](AIBackends-MiniLM-embeddings-similarity.md), and [SlideOn](SlideOn-sparse-retrieval.md).
- **Typed decisions / routing.** Use [FRIDA-Decisions-V2-1.8B](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B), not this embedder.
- **Audio.** The card does not list audio input (Qwen3.5 does not support it in the vLLM notes).

## Running it on a free Colab T4

Pick a T4 GPU. Keep Colab’s CUDA torch. Install **`sentence-transformers[image]==6.3.0`** (the card) and **`transformers>=5.19.0,<6`** (`config.json` records `transformers_version: 5.19.0`). The install cell restarts the session so Colab’s preimported transformers is replaced. Load `SentenceTransformer("ai-forever/FRIDA-Embeddings-V2-2B")` with **float16 + SDPA** (eager fallback). First run downloads **~4.4 GB** (`model.safetensors`). Do not install `flash-attn`, vLLM plugins, or the optional FLA kernels. Peak VRAM is printed in the notebook; that is not a measured Colab number in this doc.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Sentence Transformers load in **float16** (`SentenceTransformer`).
- Dense English retrieval on the card’s semantic-search / apple-pie example, plus the same idea in Russian.
- Two-stage `mixed_3`: dense top-3, then token-vector MaxSim rerank.
- A text query over three rendered document-page images (no OCR).
- Session `torch.cuda.max_memory_allocated` after cleanup.

## Links

- Model card: [ai-forever/FRIDA-Embeddings-V2-2B](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B)
- GitHub: [ai-forever/FRIDA](https://github.com/ai-forever/FRIDA)
- Source post: [x.com/2logics](https://x.com/2logics/status/2126668758508810643)
- Related decision model: [ai-forever/FRIDA-Decisions-V2-1.8B](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B)
- License: [MIT](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B/blob/main/LICENSE)
- Notebook: [`colab/FRIDA-Embeddings-V2-2B-retrieval.ipynb`](../colab/FRIDA-Embeddings-V2-2B-retrieval.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/FRIDA-Embeddings-V2-2B-retrieval.ipynb)
- Related: [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md), [pplx-embed-v2 late](pplx-embed-v2-late-0.6b-page-search.md), [Nemotron Embed visual RAG](Nemotron-3.5-Embed-1B-visual-rag.md), [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md)
