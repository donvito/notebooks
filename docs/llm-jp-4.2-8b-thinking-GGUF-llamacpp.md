# LLM-jp-4.2 8B Thinking GGUF (llama.cpp)

[`llm-jp/llm-jp-4.2-8b-thinking`](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking) is NII's **LLM-jp-4.2 8B Thinking** (Research and Development Center for Large Language Models, National Institute of Informatics): an **8,590,200,832**-parameter dense **Llama**-architecture chat model for **Japanese and English**, **Apache 2.0**, ungated, Hub created **22 December 2026** (card last updated **25 December 2026**). This notebook loads the official **`llm-jp-4.2-8b-thinking-Q4_K_M.gguf`** (**5.5 GB**) from [`llm-jp/llm-jp-4.2-8b-thinking-GGUF`](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF) through a **prebuilt** ggml-org CUDA `llama-server`. It does **not** compile llama.cpp. The [cookbook](https://github.com/llm-jp/llm-jp-4-cookbook) is the project's usage guide (Transformers, vLLM, and llama.cpp).

## Use cases

- **Japanese + English thinking chat** on a free T4, when you want NII's 8B thinking checkpoint rather than a 17 GB BF16 GGUF or a Transformers bf16 load.
- **Read or hide the analysis channel.** llama.cpp's Harmony parser (cookbook: llama.cpp **v0.6.0+**) splits reasoning from the final answer on `/v1/chat/completions`. The helper prints that split and can omit the thinking section.
- **Short STEM, coding, or bilingual prompts** at the card's eval sampler (`temperature=0.8`, `top_p=1.0`, `top_k=64`) with `reasoning_effort=low` so a T4 token budget can close the analysis channel.

## Not a good fit for

- **Compiling llama.cpp on Colab.** CUDA source builds on a free T4 have disconnected the runtime before. This notebook only unpacks the official Linux CUDA 12.8 `llama-server` tarball.
- **The published `llama-cpp-python` CUDA wheels (0.3.36).** Those vendor llama.cpp from before the cookbook's **v0.6.0** Harmony parser. Use `llama-server`, matching the [cookbook llama.cpp guide](https://github.com/llm-jp/llm-jp-4-cookbook/blob/main/llmjp4_llama-cpp/README.md).
- **The 65,536-token context on a T4.** The card lists 65,536 tokens. This notebook allocates **4,096** (the cookbook llama.cpp validation window), not the full cache.
- **BF16 GGUF (`llm-jp-4.2-8b-thinking-BF16.gguf`, 17.2 GB)** or the native safetensors in bf16. T4 has no bf16 tensor cores and ~15 GB VRAM. Q4_K_M is the free-T4 file.
- **The `openai-harmony` library tokenizer.** The card: the chat template is Harmony-compatible, but token IDs differ. Use the GGUF template (`--jinja`) or the model's bundled tokenizer.
- **Production services.** The card: these are research models; they may still generate inaccurate or undesirable outputs.

## Running it on a free Colab T4

Pick a T4 GPU. Default weights are **Q4_K_M** (5.5 GB). The server is official ggml-org `llama-server` (`b13171`, CUDA 12.8, after llama.cpp **v0.6.0** Harmony parsing): `-ngl 999`, `-c 4096`, `--jinja`, `--chat-template-kwargs '{"reasoning_effort":"low"}'`, `-fa off` on sm_75. Thinking stays **on** so demos can show the analysis channel; `low` is shorter than the template default `medium` and the card's eval `high`. Colab occupies port 8080, so the notebook binds 8081 or an ephemeral port instead of the cookbook's `--port 8080`. Completions cap at **384** tokens.

Weights plus a 4K cache should land around **7–9 GB** of 15 GB (5.5 GB file + KV). `nvidia-smi` is the VRAM counter because llama.cpp does not go through `torch.cuda.memory_allocated`. Public Hub repo — cancel any `HF_TOKEN` prompt.

## What the notebook demos

- GPU / VRAM check (`torch.cuda.is_available()`, device name, free VRAM).
- Official CUDA 12.8 `llama-server` (no compile).
- `hf_hub_download` of only Q4_K_M (not the 17.2 GB BF16 GGUF).
- A Japanese question with the thinking section printed.
- An English STEM / reasoning question with thinking printed.
- A short bilingual coding task with thinking **hidden**.
- Stop `llama-server`.

## Links

- Model card: [llm-jp/llm-jp-4.2-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking)
- GGUF: [llm-jp/llm-jp-4.2-8b-thinking-GGUF](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF)
- Cookbook: [llm-jp/llm-jp-4-cookbook](https://github.com/llm-jp/llm-jp-4-cookbook)
- Collection: [LLM-jp-4.2 Models](https://huggingface.co/collections/llm-jp/llm-jp-42-models)
- Technical blog (Japanese): [llmc.nii.ac.jp](https://llmc.nii.ac.jp/llm-jp/blog/llm-jp-4-2-8b/)
- Source post: [x.com/llm_jp](https://x.com/llm_jp/status/2136281620521066665)
- License: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/llm-jp-4.2-8b-thinking-GGUF-llamacpp.ipynb`](../colab/llm-jp-4.2-8b-thinking-GGUF-llamacpp.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/llm-jp-4.2-8b-thinking-GGUF-llamacpp.ipynb)
- Related: [Atlantic Lite 4B GGUF](Atlantic-Lite-4B-GGUF-llamacpp.md), [Granite 4.2 3B chat and tools](granite-4.2-3b-chat-tools.md), [Mellum2.1 thinking coding agent](Mellum2.1-12B-A2.5B-Thinking-coding-agent.md), [Hy-MT3 1.8B translation](Hy-MT3-1.8B-translation.md)
