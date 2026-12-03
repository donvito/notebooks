# Granite Vision 5.0 4B chart and table extraction

[`ibm-granite/granite-vision-5.0-4b`](https://huggingface.co/ibm-granite/granite-vision-5.0-4b) is IBM’s compact vision-language model for visual document understanding (Apache 2.0). Hub reports 3997.2M parameters: a 3.4B Granite 4.1 language model plus 0.6B of SigLIP2 vision encoder and projectors. It extracts chart data as CSV (or a summary / recreation code), converts cropped tables to HTML or OTSL, pulls invoice and form fields into JSON from a schema, and answers questions about document images.

## Use cases

- **Chart data out of a figure.** A slide or report has a bar or line chart and you need the underlying table. The card’s `<chart2csv>` tag expands to the trained extraction prompt; `<chart2summary>` and `<chart2code>` cover a caption and recreation code. Chart extraction supports 12 languages.
- **Cropped tables that a page parser struggles with.** Send a table crop (merged cells, complex layout) with `<tables_html>` or `<tables_otsl>`. For full-page conversion (layout, reading order, formulas), the card points at [Granite Docling v2](https://huggingface.co/ibm-granite/granite-docling-v2-2b), not this model.
- **Invoice / form fields into JSON.** Give a JSON Schema of the fields you want (the card’s VAREX-style prompt) and read back a JSON object. Validate before any automated pipeline — the card says so.
- **A short question about a document image.** Plain English prompts such as “What is the total amount due on this invoice?” or “Describe this image.”

## Not a good fit for

- **Full-page document conversion.** Use Granite Docling v2 (`ibm-granite/granite-docling-v2-2b` / `500m`). A Colab notebook for that model is in [PR #102](https://github.com/donvito/notebooks/pull/102).
- **Open-ended general VQA as the main job.** The card: the model handles simple questions about document images, but open-ended tasks are not its focus.
- **vLLM, MLX, or Docling’s PDF chart pipeline.** Those are on the card; this notebook is the Transformers snippet on a free T4.
- **Non-English instructions.** The card: prompts should be in English. Other languages and other tasks on non-English content may degrade.
- **Rerunning the card’s benchmark tables.** Those scores are not copied or remeasured here.

## Running it on a free Colab T4

Pick a T4 GPU. T4 has no native bfloat16 and no FlashAttention 2. Load **float16** (the card uses `dtype=torch.bfloat16`) with **SDPA**, then **eager**. Pin `transformers>=5.8.1` as on the card; do **not** install the card’s `torch==2.10.0` cu128 wheel (it would replace Colab’s CUDA torch). First run downloads two safetensors shards (**5.0 GB + 3.0 GB**, ~8 GB). Peak VRAM is printed in the notebook; it has **not** been measured on a real T4 in this repo. Expected peak on the short demos is **~10–12 GB** (about 8 GB of float16 weights plus vision tiles and the KV cache) — an estimate only.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Transformers load in **float16** (`AutoProcessor` + `AutoModelForImageTextToText`, `padding_side="left"`, SDPA then eager).
- The card’s `examples/chart.jpg` with `<chart2csv>`.
- The card’s `examples/invoice.png` with the published JSON-schema prompt, then “What is the total amount due on this invoice?”
- The card’s `examples/table.png` with `<tables_html>`, then “Describe this image.” on the invoice.
- Timing and `torch.cuda.max_memory_allocated` after cleanup.

## Links

- Model card: [ibm-granite/granite-vision-5.0-4b](https://huggingface.co/ibm-granite/granite-vision-5.0-4b)
- IBM Granite docs: [ibm.com/granite/docs](https://www.ibm.com/granite/docs/)
- Source post: [x.com/minutesofai](https://x.com/minutesofai/status/2127418353258000622)
- License: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/granite-vision-5.0-4b-chart-table-extraction.ipynb`](../colab/granite-vision-5.0-4b-chart-table-extraction.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/granite-vision-5.0-4b-chart-table-extraction.ipynb)
- Related: [Granite Speech 5.0 2B](granite-speech-5.0-2b-asr-translation.md), [Granite 4.2 3B](granite-4.2-3b-chat-tools.md), [OCRia-1](OCRia-1-document-parsing.md), [Nemotron 3.5 Parse](Nemotron-3.5-Parse-layout.md), [LightOnOCR-3 4B](LightOnOCR-3-4B-document-ocr.md)
