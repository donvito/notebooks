# Granite Docling V2 document conversion

[`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) and [`ibm-granite/granite-docling-v2-500m`](https://huggingface.co/ibm-granite/granite-docling-v2-500m) are IBM Granite’s compact vision-language models (Apache 2.0) that convert a page image into **DocLang** in one pass: headings, paragraphs, lists, tables with merged and header cells, LaTeX formulas, code, pictures, and reading order. [`docling-core`](https://github.com/docling-project/docling-core) exports that string to Markdown, HTML, or JSON. The notebook defaults to the **2B** on a free T4 and can switch to the **500M**.

## Use cases

- **Page-to-DocLang conversion** when you need element types, bounding boxes, and reading order in one generation, then Markdown / HTML / JSON via `DocLangDocDeserializer`.
- **Tables with merged and header cells** (OTSL cell tokens on the card: `<ched/>`, `<fcel/>`, `<nl/>`, plus merge tokens).
- **Formulas as LaTeX** and **multi-column reading order**, including task prompts such as `<doclang> [<table>]` or `<doclang> [<formula>]` when you only want those elements.
- **Apache-2.0 T4 path** next to [Nemotron 3.5 Parse](Nemotron-3.5-Parse-layout.md) (layout boxes + Markdown/HTML) and [LightOnOCR-3 0.8B](LightOnOCR-3-0.8B-document-ocr.md) (grounded OCR). This family succeeds [SmolDocling](https://huggingface.co/docling-project/SmolDocling-256M-preview) and [Granite-Docling 258M](https://huggingface.co/ibm-granite/granite-docling-258M); this repo has no older Docling notebook.
- **500M** when you want the smaller 1.2 GB checkpoint and its density router (64 tokens per tile, or 256 on dense pages). The 2B already uses 256 tokens per tile.

The 2B card reports **96.5%** content 1−NED on the authors’ 16,205-page pool; the 500M card reports **94.9%**. Those are the authors’ numbers, not this notebook.

## Not a good fit for

- **Document Q&A or free-form instructions.** The cards: the model only takes `<doclang>` and the listed task prompts; it does not follow free-form instructions or answer questions.
- **Chat, thinking, or tools.** Use [Granite 4.2 3B](granite-4.2-3b-chat-tools.md).
- **Speech.** Use [Granite Speech 5.0 2B](granite-speech-5.0-2b-asr-translation.md).
- **vLLM + MTP, MLX, or the watsonx Flash editions.** The cards describe those paths; this notebook is Transformers on a T4.
- **Handwriting as the primary task.** The cards: handwritten notes and forms are far better than Granite-Docling 258M, but printed text remains more accurate.

## Running it on a free Colab T4

Pick a T4 GPU. Pin **transformers 5.23.0** (card floor `>=5.23.0`; the vLLM snippet pins `==5.23.0`; native `GraniteDoclingForConditionalGeneration` landed in that release). Load **float32 + eager** on a T4. A Colab T4 run with **float16 + SDPA** generated 8192 `"!"` characters (token 0) and then failed DocLang deserialize — overflow / NaN logits, not invalid XML. The card’s Transformers example uses `torch.bfloat16`; keep **bfloat16 + SDPA** (eager fallback) on Ampere+ GPUs (`sm_80`, L4, A100). Hub weights are **5.4 GB** (2B) or **1.2 GB** (500M); the 2B in float32 is about **~10 GB** of VRAM and fits a 15 GB T4. PDF pages are rendered at **144 DPI** (`pypdfium2`, as on the card). `max_new_tokens` is **8192**, not the card’s 16384. Decode with `skip_special_tokens=False`. The notebook also guards degenerate generations (mostly `"!"` / one repeated token) so they print a dtype hint instead of a deserialize error.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Load the 2B in **float32 + eager** on T4 / **bfloat16 + SDPA** on Ampere+ (switch `VARIANT` to `"500m"`).
- Page 8 of Attention Is All You Need (Table 2) → DocLang, then Markdown/HTML via `docling-core`.
- Page 3 of the same paper (two-column body, Scaled Dot-Product Attention formula) → DocLang and export.

## Links

- Model cards: [ibm-granite/granite-docling-v2-2b](https://huggingface.co/ibm-granite/granite-docling-v2-2b) · [ibm-granite/granite-docling-v2-500m](https://huggingface.co/ibm-granite/granite-docling-v2-500m)
- Technical report: [arXiv:2611.37727](https://arxiv.org/abs/2611.37727)
- Playground: [granite-docling-v2-playground](https://huggingface.co/spaces/ibm-granite/granite-docling-v2-playground)
- DocLang spec: [doclang.ai](https://doclang.ai/)
- Source post: [x.com/pricepertoken](https://x.com/pricepertoken/status/2127440479104946279)
- Notebook: [`colab/granite-docling-v2-document-conversion.ipynb`](../colab/granite-docling-v2-document-conversion.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/granite-docling-v2-document-conversion.ipynb)
- Related: [Nemotron 3.5 Parse](Nemotron-3.5-Parse-layout.md), [LightOnOCR-3 0.8B](LightOnOCR-3-0.8B-document-ocr.md), [LightOnOCR-3 4B](LightOnOCR-3-4B-document-ocr.md), [OCRia-1](OCRia-1-document-parsing.md), [Unlimited-OCR-2](Unlimited-OCR-2-document-ocr.md), [Xiaomi-OCR-0](Xiaomi-OCR-0-document-ocr.md), [Granite 4.2 3B](granite-4.2-3b-chat-tools.md), [Granite Speech 5.0 2B](granite-speech-5.0-2b-asr-translation.md)
