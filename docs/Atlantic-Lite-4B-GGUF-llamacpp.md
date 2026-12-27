# Atlantic Lite 4B 1.0 GGUF (llama.cpp)

[`krummholz-ai/Atlantic-Lite-4B-1.0`](https://huggingface.co/krummholz-ai/Atlantic-Lite-4B-1.0) is Krummholz AI LLC's **Atlantic Lite 4B 1.0** (released 7 December 2026, Apache 2.0): **4,539,265,536** parameters (**4,205,751,296** text and **333,514,240** vision), packaged as GGUF. It reads **text and images**. This notebook loads the card's phone/laptop file **`krummholz-atlantic-lite-4b-1.0-Q4_K_M.gguf`** (2.74 GB) plus **`mmproj-krummholz-atlantic-lite-4b-1.0-f16.gguf`** (0.67 GB) through a **prebuilt** official llama.cpp CUDA `llama-server`. It does **not** compile llama.cpp.

## Use cases

- **Small on-device text chat** from a 2.7 GB Q4_K_M GGUF the card sizes for phones and laptops.
- **A short image question** by passing the vision projector with `--mmproj` (the card's llama.cpp path).
- **Cite-or-abstain prompts** that ask for a source in the request, or a plain "I don't know" when that source does not support an answer. The card calls a justified abstention a plain "I don't know" where the evidence does not support an answer.

## Not a good fit for

- **Compiling llama.cpp on Colab.** CUDA source builds on a free T4 have disconnected the runtime before. This notebook only unpacks the official Linux CUDA 12.8 `llama-server` tarball.
- **The 262,144-token context.** The card says the model has 262,144 tokens and they run it with **`-c 32768`**. This notebook uses that 32,768 window, not the full 262K cache.
- **Whole-web search from a plain chat app.** The GGUF chat template does not carry the Krummholz constitution or tools. Without the [search kit](https://huggingface.co/krummholz-ai/Atlantic-Lite-4B-1.0/tree/main/search), the model answers from its weights alone. The kit's web search needs no key (Wikipedia plus a bundled site index); a Brave Search API key is optional for the whole web. This notebook does not run the kit.
- **OpenAI `tools` on llama-server.** The card did not test passing tools through the OpenAI `tools` field on 1.0 and does not recommend it. Tool calls use `<tool_call>{"version": "krummholz-readonly-tools-v2", ...}</tool_call>`.
- **Unfiltered production chat.** Alone, Lite 4B 1.0 gave a harmful reply to 10 of 300 HarmBench prompts. The card says to run it behind the [Krummholz harness](https://huggingface.co/krummholz-ai/krummholz-harness) or an equivalent filter; they have not measured 1.0 behind the harness.
- **The Q5_K_M or bf16 GGUF, or the `native/` safetensors.** Those are larger laptops/desktops and full-precision files. This notebook uses Q4_K_M, the file the card measured.

## Running it on a free Colab T4

Pick a T4 GPU. Default weights are **Q4_K_M** (2.74 GB) + **mmproj-f16** (0.67 GB). The server is official ggml-org `llama-server` (`-ngl 999`, `-c 32768`, `--mmproj`, `--jinja`, `-fa off` on sm_75). The card's one-liner is the same command without the T4 FlashAttention off switch. Thinking is on by default on the card; demos pass `--reasoning off` so replies stay short. Colab occupies port 8080, so the notebook binds 8081 or an ephemeral port instead of the card's `--port 8080`. The template does not handle `/no_think`. Lite has no `reasoning_effort` setting.

Weights plus the 32K cache should land well under 15 GB (Q4_K_M + projector are ~3.4 GB). `nvidia-smi` is the VRAM counter because llama.cpp does not go through `torch.cuda.memory_allocated`. Public Hub repo — cancel any `HF_TOKEN` prompt.

## What the notebook demos

- GPU / VRAM check (`torch.cuda.is_available()`, device name, free VRAM).
- Official CUDA 12.8 `llama-server` (no compile).
- `hf_hub_download` of only Q4_K_M + the f16 mmproj.
- A short text chat.
- One image question through `/v1/chat/completions` with `--mmproj` and a `data:` URL.
- A cite-or-"I don't know" prompt that uses a short excerpt in the request (no search API key).
- Stop `llama-server`.

## Links

- Model card: [krummholz-ai/Atlantic-Lite-4B-1.0](https://huggingface.co/krummholz-ai/Atlantic-Lite-4B-1.0)
- Flagship sibling: [Atlantic 27B 1.0](https://huggingface.co/krummholz-ai/Atlantic-27B-1.0)
- Search kit: [search/](https://huggingface.co/krummholz-ai/Atlantic-Lite-4B-1.0/tree/main/search)
- Harness: [krummholz-ai/krummholz-harness](https://huggingface.co/krummholz-ai/krummholz-harness)
- Release notes: [krummholz.ai/field-notes/atlantic-1-0](https://krummholz.ai/field-notes/atlantic-1-0/)
- Source post: [x.com/lmoroney](https://x.com/lmoroney/status/2131257531737800871)
- License: [Apache 2.0](https://huggingface.co/krummholz-ai/Atlantic-Lite-4B-1.0/blob/main/LICENSE)
- Notebook: [`colab/Atlantic-Lite-4B-GGUF-llamacpp.ipynb`](../colab/Atlantic-Lite-4B-GGUF-llamacpp.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Atlantic-Lite-4B-GGUF-llamacpp.ipynb)
- Related: [Ternary Bonsai 2 4B](Ternary-Bonsai-2-4B-llamacpp.md), [LFM3-1.7B Uncensored GGUF](LFM3-1.7B-Uncensored-GGUF-llamacpp.md), [Qwen3.5-4B-Memory-V2 fact extraction](Qwen3.5-4B-Memory-V2-fact-extraction-gguf.md)
