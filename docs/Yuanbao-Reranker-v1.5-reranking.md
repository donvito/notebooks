# Yuanbao-Reranker v1.5 reranking

[`tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B`](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B) (**0.410B**) and [`tencent/Tencent-Yuanbao-Reranker-v1.5-2B`](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B) (**2.370B**) are Tencent Yuanbao Search’s dense pointwise decoder cross-encoder rerankers. Both are structurally pruned from a trained Yuanbao-Reranker v1 checkpoint (FFN width and depth; the 2B also prunes GQA heads), then recovered with a ranking-aware objective. Architecture is plain Qwen3 (`Qwen3ForCausalLM`) — the cards: no mask, no sparse kernel, no custom code. Hub language tags: **English, Chinese, multilingual**. Released **2026-11-30**. Public, not gated. Hub license tag is **`other`** (`tencent-yuanbao-reranker-license`); the cards: [Tencent Yuanbao-Reranker license](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B/blob/main/LICENSE). Architecture and tokenizer derive from Qwen3, Copyright 2025 Alibaba Group Holding Limited, licensed under Apache-2.0.

This notebook uses the cards’ **Transformers Quick start** (`AutoTokenizer` + `AutoModelForCausalLM`, Yuanbao **v1** prompt, last-token `sigmoid(z_yes - z_no)` with `YES_ID, NO_ID = 9693, 2152`). Not vLLM, and not `generate()`.

## Use cases

- **Rerank retriever candidates** (FAQ, web search, RAG) when you already have a first-stage list and want a yes/no cross-encoder score per query–passage pair. Scoring is pointwise; one candidate per forward pass is the cards’ reference path (left-pad if you batch).
- **A T4-sized smoke of both sizes** so you can compare 0.4B vs 2B ordering on the same query before you pick a serving size. Hub files are **820.3 MB** (0.4B) and **4.7 GB** (2B); card weight-file sizes are 0.76 GiB and 4.41 GiB.
- **English and Chinese (and other languages on the Hub tag)** query–passage pairs with the same v1 template. The cards list `en`, `zh`, and `multilingual`; evaluation panels on the cards include CMTEB-R and MMTEB-R (authors’ numbers, not this notebook).

## Not a good fit for

- **First-stage retrieval or embedding a corpus.** These checkpoints score a query with one document. For dense / late-interaction / sparse search see [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md), [FRIDA-Embeddings-V2-2B](FRIDA-Embeddings-V2-2B-retrieval.md), [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md), and [SlideOn](SlideOn-sparse-retrieval.md).
- **Chat or `generate()`.** The cards: trained for ranking with a two-token yes/no readout; not a chat model; no `generation_config.json`.
- **The Qwen3-Reranker prompt.** The cards: scoring with `<think>\n\n</think>\n\n` silently changes the token sequence and the score. Use the Yuanbao **v1** layout (four-newline cue after the assistant header). Do not `apply_chat_template` for scoring.
- **Matching the cards’ printed nDCG tables or Quick start decimals.** Those used Top-100 from Qwen3-Embedding-0.6B, MTEB v1.38.9, FP16 (tables) or the authors’ bf16 run (Quick start). This notebook loads **float16 + SDPA** on a T4.
- **The unpruned v1 0.6B / 4B sources, vLLM serving, or FlashAttention-2 on a free T4.** A T4 (`sm_75`) cannot run FlashAttention-2 and has no native bfloat16.
- **Images, audio, or page-image search.** Text pairs only.

## Running it on a free Colab T4

Pick a T4 GPU. Keep Colab’s CUDA torch. Install **`transformers>=5.2.0`** (`config.json` records `transformers_version: 5.2.0`) and `accelerate`. Do not install `flash-attn`. Load with **float16** and **sdpa** (eager fallback), `device_map="cuda"`. First run downloads **~0.82 GB** then **~4.7 GB**; the notebook loads one checkpoint at a time and keeps the 2B for the later demos. Peak VRAM is printed in the notebook; that is not a measured Colab number in this doc.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Transformers load of the **0.4B** in **float16**, then the card’s capital-of-China example.
- The same candidate list on **0.4B and 2B**, plus a v1 vs Qwen3-template score check on one pair.
- A 20-candidate RAG-style rerank (lexical first stage, then 2B), top-5 before/after.
- English and Chinese queries over mixed English/Chinese passages (2B).
- Session `torch.cuda.max_memory_allocated` after cleanup.

## Links

- Model cards: [0.4B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B) · [2B](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B)
- GitHub: [Tencent/Tencent-Yuanbao-Reranker-v1.5](https://github.com/Tencent/Tencent-Yuanbao-Reranker-v1.5)
- Source post: [x.com/HuggingPapers](https://x.com/HuggingPapers/status/2128008237098078225)
- License: [Tencent Yuanbao-Reranker license](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B/blob/main/LICENSE) (Hub `license: other`)
- Notebook: [`colab/Yuanbao-Reranker-v1.5-reranking.ipynb`](../colab/Yuanbao-Reranker-v1.5-reranking.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Yuanbao-Reranker-v1.5-reranking.ipynb)
- Related: [FRIDA-Embeddings-V2-2B](FRIDA-Embeddings-V2-2B-retrieval.md), [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md), [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md), [SlideOn](SlideOn-sparse-retrieval.md)
