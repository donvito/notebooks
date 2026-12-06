# Ai2 DR Tulu 2 4B deep research

[`allenai/DR-Tulu2-4B`](https://huggingface.co/allenai/DR-Tulu2-4B) is Ai2’s dense 4B Deep Research agent ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)): RL post-trained from [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) with no SFT and no teacher distillation (`Qwen3_5ForConditionalGeneration`, Hub **4.54B** parameters). Hub weights are two safetensors shards (**5.0 GB + 4.1 GB**). The card: given a text question plus search and web-terminal tools, it searches, reads documents, and reasons over many turns before a short answer or a long-form report. This notebook is that loop on a tiny **offline mock corpus** so free Colab needs no search API key.

The [card](https://huggingface.co/allenai/DR-Tulu2-4B) reports state-of-the-art results among open Deep Research agents on 9 of 10 benchmarks (mean **49.3** vs starting Qwen3.5-4B **30.8**). Those are the card’s figures, not a measurement from this notebook.

## Use cases

- **A small Deep Research agent that calls search, then reads a page.** The card’s tools are `search` (titles and snippets, not verified evidence) and `webterminal` (`browse <url>` plus a focused `rg` / `head` pipeline). Use this notebook to see that XML tool-call loop before you wire the [allenai/dr-tulu2](https://github.com/allenai/dr-tulu2) eval client.
- **Trying the 4B checkpoint when you do not have Serper or Jina keys.** The card’s live-web eval uses those APIs. Training used simulated local search environments instead of live web. The notebook’s default backend is a labelled mock corpus; Wikimedia OpenSearch is an optional no-key switch.
- **A T4-sized Apache-2.0 sibling of [MolmoWeb2 4B](molmoweb2-4b-web-agent.md).** Both are Qwen3.5-4B fine-tunes from Ai2. MolmoWeb2 predicts the next browser action from a screenshot. DR Tulu 2 is text-only research with search tools, not a visual web agent.

## Not a good fit for

- **The card’s 128K-token, 150-tool-call research session on a free T4.** Hardware on the card is one BF16-capable GPU with **24 GB** VRAM, **32 GB** RAM, and **10 GB** disk. This notebook keeps `max_new_tokens` in the low hundreds and caps tool calls.
- **Open-ended coding, or answering from parametric knowledge alone.** The card: the model is a Deep Research agent with search and web-terminal tools, not a general coding agent and not a knowledge-only chat model.
- **vLLM + Docker BM25 + GPT-4.1 grading.** That is the official eval client. This notebook loads Transformers on a T4.
- **A rerun of BrowseComp, GAIA, HLE, or the other card benchmarks.** Those live-web numbers used Serper, Jina, and LLM judges. This notebook does not grade.
- **Phishing dossiers, unreviewed persuasive reports, or combining sources into harmful operational guidance.** The card lists those as misuses.

## Running it on a free Colab T4

Pick a T4 GPU. Pin `transformers==5.6.2` (`config.json` and the official client `requirements.txt`). Do not reinstall Colab’s CUDA torch or torchvision. Do not install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. Load **float16 + SDPA** (eager if SDPA refuses Qwen3.5’s hybrid stack) with `AutoTokenizer` (the Hub repo has no `preprocessor_config.json`), `device_map="auto"`, and `low_cpu_mem_usage=True`. First run downloads **9.1 GB**. Peak VRAM is estimated around **~11 GB** (9.1 GB fp16 weights plus a small KV cache); host RAM should stay under ~12 GB because weights stream to the GPU. The card’s BF16 128K row is not this notebook.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Load DR-Tulu2-4B in float16 (SDPA, then eager) with `AutoTokenizer` (the Hub repo has no `preprocessor_config.json`, so `AutoProcessor` cannot load).
- A mock `search` + `webterminal` tool loop over hard-coded MOCK documents (optional Wikimedia no-key backend).
- One single-source question (Helios-4 peak DC output) and one two-source question (Port Meridian harbour master and Site K peak).
- Session peak VRAM after cleanup.

## Links

- Model card: [allenai/DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B)
- Source post: [x.com/allen_ai](https://x.com/allen_ai/status/2127798098780909912)
- Paper: [allenai.org/papers/dr-tulu2](https://allenai.org/papers/dr-tulu2)
- Code: [github.com/allenai/dr-tulu2](https://github.com/allenai/dr-tulu2)
- Collection: [allenai/dr-tulu2](https://huggingface.co/collections/allenai/dr-tulu2)
- License: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/DR-Tulu2-4B-deep-research.ipynb`](../colab/DR-Tulu2-4B-deep-research.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/DR-Tulu2-4B-deep-research.ipynb)
- Related: [MolmoWeb2 4B web agent](molmoweb2-4b-web-agent.md), [LFM3-1.7B chat and tools](LFM3-1.7B-chat-tools.md), [BotPsy-0.8B tool-calling assistant](BotPsy-0.8B-tool-calling-assistant.md)
