# Soma-1X Lite document parsing

[`AminiTech/Soma-1X-lite`](https://huggingface.co/AminiTech/Soma-1X-lite) is Amini’s ~2.2B (Hub: 2213.2M) Apache-2.0 document-parsing vision-language model, fine-tuned from [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B). It reads one page image and writes labeled layout blocks in reading order: semantic class, 0–1000 bounding box, and text. Tables are HTML; displayed equations are LaTeX. The Hub file is `model.safetensors` (4.4 GB), public and not gated. The card’s Transformers path is `Qwen3_5ForConditionalGeneration` / `AutoProcessor` with the shipped `system_prompt.txt` and `user_prompt.txt`.

The card reports 84.7 on olmOCR-Bench, 84.37 on OmniParse-Bench (86.53 with a multi-pass harness that this notebook does not run), and a 2.90% mean character error rate on an internal ten-language African transcription set. Those are the card’s numbers, not this notebook.

## Use cases

- **Scanned forms and register pages** where you need the table grid as HTML (`<table>` / `<tr>` / `<th>` / `<td>`, with `rowspan` / `colspan` for merged cells) plus a box for the table as a whole, without a separate table detector.
- **Handwritten notes and correspondence** when stamps, signatures, and body text should be separate labeled blocks (the card’s 1927 government-correspondence example). A signature block is empty by design.
- **Pages with displayed math** when the formula should come out as LaTeX (`\[` … `\]`), not a bitmap caption.
- **African-language scans** (the card lists Swahili, Yoruba, Hausa, Wolof, Lingala, Xhosa, Afrikaans, Kinyarwanda, Chichewa, and Sango, plus English, French, and Spanish) when dotted / hooked letters and open vowels have to be kept as written. This notebook does not rerun that evaluation.

## Not a good fit for

- **vLLM serving, llama.cpp, or Ollama.** This notebook is the card’s Hugging Face Transformers path on a free T4. GGUF builds live at [`AminiTech/Soma-1X-lite-GGUF`](https://huggingface.co/AminiTech/Soma-1X-lite-GGUF).
- **Matching the card’s 16,384-token decode on 16 GB.** The card generates with `max_new_tokens=16384`. This notebook caps at 4096 so a T4 can finish.
- **A native JSON schema API.** The model writes `<block>` tags. JSON in the notebook is parsed from those tags.
- **General chat or VQA.** Use a general vision-language model. Soma is a document parser.
- **A rerun of olmOCR-Bench / OmniParse-Bench numbers.** Those are the card’s scores, not this notebook.

## Running it on a free Colab T4

Pick a T4 GPU. T4 has no native bfloat16. Load **float16** (the card uses `torch_dtype=torch.bfloat16`) with **SDPA**, then **eager** if SDPA refuses Qwen3.5 linear-attention layers. Pin `transformers==5.21.0` (the version recorded in `config.json`). Do not reinstall Colab’s torch. Do not install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. First run downloads **4.4 GB**. PDF pages use the card’s PyMuPDF recipe (`long_edge=1792`). Peak VRAM during a long page should stay well under 16 GB (estimate from the 4.4 GB weight file plus a 1792 px page and a few thousand generated tokens, **not a measured Colab run**). The notebook prints `torch.cuda.max_memory_allocated` at the end.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Card Transformers load in **float16** (`Qwen3_5ForConditionalGeneration` + `system_prompt.txt` / `user_prompt.txt`, thinking off, greedy decoding).
- Page 8 of Attention Is All You Need (Table 2) → HTML table blocks, with boxes drawn on the page.
- A handwritten resignation letter.
- Page 3 of the same paper → displayed equations as LaTeX.
- Per-page generate time and session peak VRAM after cleanup.

## Links

- Model card: [AminiTech/Soma-1X-lite](https://huggingface.co/AminiTech/Soma-1X-lite)
- GGUF (llama.cpp / Ollama): [AminiTech/Soma-1X-lite-GGUF](https://huggingface.co/AminiTech/Soma-1X-lite-GGUF)
- Source post: [x.com/AminiTech](https://x.com/AminiTech/status/2125643777381412998)
- License: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/soma-1x-lite-document-parsing.ipynb`](../colab/soma-1x-lite-document-parsing.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/soma-1x-lite-document-parsing.ipynb)
- Related: [OCRia-1](OCRia-1-document-parsing.md), [LightOnOCR-3 0.8B](LightOnOCR-3-0.8B-document-ocr.md), [LightOnOCR-3 4B](LightOnOCR-3-4B-document-ocr.md), [OvisOCR3](OvisOCR3-structured-json.md)
