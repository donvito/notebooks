# EmbeddingNandi-150M multilingual embeddings

[`FrontiersMind/EmbeddingNandi-150M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-150M) is FrontiersMind’s compact long-context embedding model ([Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)), fine-tuned from [`FrontiersMind/NandiBERT-150M`](https://huggingface.co/FrontiersMind/NandiBERT-150M). The card: **146M** parameters, **768-d** vectors (Matryoshka 512 / 256 / 128), **16,384**-token window, mean pooling (task prompt included) then L2 normalize, cosine similarity. Languages: English; 13 Indic languages in native script and romanized text such as Hinglish; Arabic, Indonesian, Malay. Hub files are **292.2 MB** `model.safetensors` (bfloat16). Load with Sentence Transformers and `trust_remote_code=True`. A larger sibling is [`EmbeddingNandi-450M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-450M) (450M, 1,024-d, 32K context) — not loaded here.

## Use cases

- **Cross-lingual FAQ or ticket search** when queries and docs mix English, Hindi, and Hinglish (or other languages on the card). The card’s search prompts are `task: search result | query: {query}` and `title: none | text: {content}`; `encode_query` / `encode_document` add them.
- **Sentence similarity, clustering, or near-duplicate detection** with the symmetric `SentenceSimilarity` / `Clustering` prompts (`task: sentence similarity | query: …`).
- **One-pass embedding of a long document** (up to 16K tokens) for RAG, without a separate chunking step. Lower `model.max_seq_length` if you only have short texts.

## Not a good fit for

- **Image, audio, or video embeddings.** This checkpoint is text. For page images see [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md), [pplx-embed-v2 late](pplx-embed-v2-late-0.6b-page-search.md), or [Nemotron Embed visual RAG](Nemotron-3.5-Embed-1B-visual-rag.md).
- **Sparse inverted-index search.** See [SlideOn](SlideOn-sparse-retrieval.md).
- **Languages outside the card list**, or matching the card’s printed MTEB / Quick Start decimals. Those are the authors’ numbers (MTEB at float32; Quick Start scores from their run). This notebook loads **float16** on a T4.
- **The 450M / 32K sibling.** Use [`FrontiersMind/EmbeddingNandi-450M`](https://huggingface.co/FrontiersMind/EmbeddingNandi-450M) when you want that larger encoder; this notebook does not load it.

## Running it on a free Colab T4

Pick a T4 GPU. Keep Colab’s CUDA torch. Install the **card-tested** pins: **`sentence-transformers==6.1.0`** and **`transformers==5.20.2`** (`config.json` records `transformers_version: 5.20.2`; sentence-transformers 6.1.0 also needs `huggingface_hub>=1.3.0,<2`). Do not let Colab’s newer sentence-transformers float: `encode` then raises `Could not determine how to call processor of type NandiEncoderTokenizer for modality 'text'`. Load `SentenceTransformer("FrontiersMind/EmbeddingNandi-150M", trust_remote_code=True)` with **`model_kwargs={"dtype": torch.float16}`** on a T4 — that is the card’s GPU snippet when native bfloat16 is absent. First run downloads **~0.3 GB**. Peak VRAM is printed in the notebook; that is not a measured Colab number in this doc.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Sentence Transformers load in **float16** (`trust_remote_code=True`).
- Cross-lingual cosine similarity (English / Hindi / Hinglish) with `prompt_name="SentenceSimilarity"`.
- The card’s Quick Start multilingual search (`encode_query` / `encode_document`) plus a `truncate_dim=256` Matryoshka shape print.
- One-pass embedding of a multi-paragraph return-policy note, ranked against two short distractors.
- Session `torch.cuda.max_memory_allocated` after cleanup.

## Links

- Model card: [FrontiersMind/EmbeddingNandi-150M](https://huggingface.co/FrontiersMind/EmbeddingNandi-150M)
- Sibling: [FrontiersMind/EmbeddingNandi-450M](https://huggingface.co/FrontiersMind/EmbeddingNandi-450M)
- Launch blog: [frontiersmind.ai/blog/embeddingnandi](https://www.frontiersmind.ai/blog/embeddingnandi/)
- Source post: [x.com/FrontiersMind](https://x.com/FrontiersMind/status/2126351104715972707)
- License: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/EmbeddingNandi-150M-multilingual-embeddings.ipynb`](../colab/EmbeddingNandi-150M-multilingual-embeddings.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/EmbeddingNandi-150M-multilingual-embeddings.ipynb)
- Related: [EmbeddingGemma 2](embeddinggemma-2-inference-similarity.md), [OmniEVIE-4B](OmniEVIE-4B-multimodal-retrieval.md), [AIBackends MiniLM](AIBackends-MiniLM-embeddings-similarity.md), [SlideOn](SlideOn-sparse-retrieval.md)
