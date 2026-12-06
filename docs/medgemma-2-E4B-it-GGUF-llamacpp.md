# MedGemma 2 E4B GGUF (llama.cpp)

Google’s MedGemma 2 E4B (instruction-tuned) is a compact multimodal health model on **Gemma 4 E4B** (Hub: architecture `gemma4`, pipeline `any-to-any`). The official card [`google/medgemma-2-E4B-it`](https://huggingface.co/google/medgemma-2-E4B-it) is **gated** (Health AI Developer Foundations terms). This notebook loads Unsloth’s **ungated** GGUF [`unsloth/medgemma-2-E4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF) through llama.cpp `llama-server` (official CUDA 12.8 build **[b13034](https://github.com/ggml-org/llama.cpp/releases/tag/b13034)**). Licence on the Hub is `other` — [HAI-DEF terms](https://developers.google.com/health-ai-developer-foundations/terms). **Not for clinical use.**

## Use cases

- **Try MedGemma 2 E4B on a free Colab T4** without accepting the gated official card. Unsloth’s **UD-Q4_K_XL** file is 5.13 GB (the quant Unsloth recommends); the 26B-A4B sibling is about 17 GB at 4-bit and does not fit this path.
- **Medical-education Q&A** with an explicit “not medical advice / not a medical device” system prompt, for developers who want a short plain-language answer rather than a clinical workflow.
- **A mock tool-calling loop** that matches what [@googledevs](https://x.com/googledevs/status/2128537529557418339) describes (FHIR-style record queries, clinical calculations, cited guidelines): a fake `get_patient_observations` tool returns synthetic labs, then `calculate_egfr` runs CKD-EPI creatinine 2021 ([Inker et al., *N Engl J Med* 2021](https://www.nejm.org/doi/full/10.1056/NEJMoa2102953)) in Python.
- **Optional image understanding** of a public-domain PA chest X-ray (Stillwaterising, CC0; URL from the official card) through `mmproj-F16.gguf` if `llama-server` accepts the multimodal request.

## Not a good fit for

- **Diagnosis, treatment, counselling, or a real EHR.** The Unsloth card: not for clinical use; outputs can be wrong and must be independently verified. Demos use **synthetic** patient data only.
- **The gated Transformers checkpoint.** `google/medgemma-2-E4B-it` needs Hub access. This notebook never requests an HF token.
- **MedGemma 2 26B-A4B on a 15 GB T4.** Unsloth’s 4-bit of that size is about 17 GB.
- **The card’s 128K context.** The notebook caps context at **8,192** tokens.
- **Compiling llama.cpp on Colab.** CUDA source builds on a free T4 repeatedly disconnect the runtime (see [PR #82](https://github.com/donvito/notebooks/pull/82)). This notebook unpacks the official CUDA 12.8 tarball for **b13034**.
- **Live FHIR, live clinical calculators, or audio.** E4B can take audio in the full stack (`llama-mtmd-cli`); this notebook does not.

## Running it on a free Colab T4

Pick a T4 GPU. Default weights are **UD-Q4_K_XL** (5.13 GB) plus **mmproj-F16** (~990 MB). The server is official ggml-org `llama-server` (`-ngl 99`, `-fa off`, `--min-p 0`, `-c 8192`, `--jinja`, `--mmproj`). Expected used VRAM is about **7–9 GB** on 15 GB (weights plus projector, KV, and compute buffers) — an **estimate**, not a measured Colab number. Architecture is `gemma4`; [`ggml-org/medgemma-2-E4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF) is the mainline conversion of the same checkpoint.

Thinking is **off** (`chat_template_kwargs: {"enable_thinking": false}`). Unsloth notes `--reasoning-budget 0` does not turn thinking off. Sampling from Unsloth / Gemma 4: `temperature=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`.

Public Hub repo — cancel any `HF_TOKEN` prompt.

## What the notebook demos

- GPU / VRAM check (`torch.cuda.is_available()`, device name, free VRAM).
- Official llama.cpp **b13034** CUDA 12.8 `llama-server` (no compile).
- `huggingface_hub` download of only the Unsloth UD-Q4_K_XL GGUF and `mmproj-F16` (no token).
- Medical-education Q&A with a not-medical-advice framing.
- Mock FHIR observations + CKD-EPI 2021 eGFR tool loop on synthetic data, then a sourced summary.
- Optional public-domain chest X-ray description (skipped if multimodal fails).
- Stop the server and free VRAM.

## Links

- Official card (gated): [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it)
- GGUF (ungated, this notebook): [unsloth/medgemma-2-E4B-it-GGUF](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF)
- Mainline GGUF: [ggml-org/medgemma-2-E4B-it-GGUF](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF)
- Source post: [x.com/Google](https://x.com/Google/status/2128538250834772238)
- Tool-use / sizes: [x.com/googledevs](https://x.com/googledevs/status/2128537529557418339)
- Unsloth run guide: [unsloth.ai/docs/models/medgemma-2](https://unsloth.ai/docs/models/medgemma-2)
- Licence: [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms)
- Notebook: [`colab/medgemma-2-E4B-it-GGUF-llamacpp.ipynb`](../colab/medgemma-2-E4B-it-GGUF-llamacpp.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/medgemma-2-E4B-it-GGUF-llamacpp.ipynb)
- Related: [NetraV4 medical VQA](NetraV4-medical-vqa.md), [cbx-healthcare-speech-to-text 0.6B](cbx-healthcare-speech-to-text-0.6B-medical-asr.md), [Inkling 2 Mini UD-Q3 GGUF](Inkling-2-Mini-UD-Q3-GGUF-llamacpp.md)
