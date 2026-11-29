# OCRia-nano-1 8.1M CPU document parsing

[`llamaindex/OCRia-nano-1`](https://huggingface.co/llamaindex/OCRia-nano-1) is LlamaIndex’s 8.1M-parameter CPU document-parsing pipeline (ONNX). It runs inside [LiteParse](https://github.com/run-llama/liteparse) (`pip install liteparse`, Apache-2.0): a line detector, a script router, four CTC recognizers (Latin, CJK, RTL Arabic/Hebrew, world-script ~17 scripts), and LayoutNet (tables + 13 layout classes). The models are distilled from [OCRia-1](OCRia-1-document-parsing.md) (4B VLM). The card reports **426 ms/page** on one CPU core, **27.8 pages/s** on 16 vCPUs, and **59.2** on ParseBench-2 versus Indra 55.1, Marker 52.5, and LiteParse+Tesseract 48.7. Those are the card’s numbers, not this notebook.

Weights are `license: other` ([OCRia-nano-1 Model License](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE), modified OpenRAIL-M). Research use is free. Commercial use has revenue/funding thresholds and a Competing Service restriction; read the LICENSE on the card. LiteParse itself stays Apache-2.0.

## Use cases

- **Bulk digitising scanned archives on CPU-only servers.** No GPU, ~60–75 MB of models plus ONNX Runtime, PDFs and images in, Markdown/text/JSON out.
- **Local parsing of sensitive documents.** The pipeline runs in-process. Nothing is sent to LlamaParse or another cloud OCR API.
- **Pre-parsing PDFs for RAG.** Markdown (tables as Markdown or HTML with `colspan` / `rowspan`) is a cheap CPU step before you embed or index the text.
- **Browser / edge parsing via WASM.** The card lists a WebAssembly path (`@llamaindex/liteparse-wasm`). This notebook is the Python/CPU Colab path, not the WASM demo.

## Not a good fit for

- **Charts that need semantic reading.** LayoutNet reconstructs tables and layout blocks; it does not turn a plotted chart into a data table the way OCRia-1 does.
- **Handwriting-heavy pages or complex math.** The card describes printed-line OCR and layout, not a handwriting or LaTeX specialist.
- **Commercial use above the license thresholds, or a competing document-parsing product, without a license.** Research use is free; read the [LICENSE](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE) before shipping a product.
- **When the 4B teacher is the better tool.** Use [OCRia-1](OCRia-1-document-parsing.md) on a T4 for merged-cell HTML tables, chart-as-data, and the card’s higher ParseBench scores.

## Running it on a free Colab T4

A free Colab **CPU** runtime is enough. A T4 runtime also works; this is a CPU ONNX model and does not use VRAM. First run downloads about **60–75 MB** (`models.pull("ocria-nano")`). Python >= 3.10. PyPI wheels are manylinux x86_64 (Colab’s default).

## What the notebook demos

- CPU / optional-GPU environment check (a GPU is not required).
- `models.pull("ocria-nano")` with download timing.
- A generated scanned invoice page with a table → Markdown.
- JSON layout blocks (`extract_blocks`) with bounding boxes drawn on the page.
- Per-page timing on a short PDF, and a Tesseract-backend comparison when that backend runs.

## Links

- Model card: [llamaindex/OCRia-nano-1](https://huggingface.co/llamaindex/OCRia-nano-1)
- Source post: [x.com/llama_index](https://x.com/llama_index/status/2124952874316632394)
- LiteParse: [GitHub](https://github.com/run-llama/liteparse) · [OCRia-nano guide](https://developers.llamaindex.ai/liteparse/guides/ocria-nano/) · [PyPI](https://pypi.org/project/liteparse/)
- License: [OCRia-nano-1 Model License](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE) (`other`)
- Notebook: [`colab/OCRia-nano-1-cpu-document-parsing.ipynb`](../colab/OCRia-nano-1-cpu-document-parsing.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/OCRia-nano-1-cpu-document-parsing.ipynb)
- Related: [OCRia-1 4B](OCRia-1-document-parsing.md), [Indra OCR 1M](Indra-OCR-1M-document-ocr.md), [LightOnOCR-3 0.8B](LightOnOCR-3-0.8B-document-ocr.md), [MiniCPM-OCR 1.0](MiniCPM-OCR-1.0-document-ocr.md)
