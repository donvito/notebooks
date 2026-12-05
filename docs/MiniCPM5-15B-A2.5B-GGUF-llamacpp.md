# MiniCPM5-15B-A2.5B GGUF (llama.cpp)

[`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) is OpenBMB’s sparse MoE text model (15B total / 2.5B active, Apache-2.0, public, not gated), released 3 December 2026. The card describes it as a foundation model for on-device agents: coding, tool use, reasoning, hybrid thinking / non-thinking modes, and long context. This notebook loads the official **Q4_K_M** GGUF from [`openbmb/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) through llama.cpp `llama-server` (build **b12847** or later).

## Use cases

- **Try MiniCPM5-15B-A2.5B on a free Colab T4** when you want the official Q4_K_M GGUF rather than BF16 Transformers, vLLM, or SGLang. Q4_K_M is the GGUF the card lists as fitting memory-constrained hardware.
- **Compare thinking and non-thinking replies** on the same GPU session: a short writing prompt with thinking off, then a math problem with thinking on so you can see the `<think>` trace next to the final answer.
- **A mock tool-calling loop** (`get_weather` executed in Python and fed back) to see how the GGUF emits and consumes a tool call before you wire a real API.
- **On-device-style agent work** the card lists — coding, tool use, and reasoning — at 2.5B active parameters.

## Not a good fit for

- **Q8_0 (~16 GB) or BF16 (~30 GB) on a 15 GB T4.** Those GGUF files do not fit; stay on Q4_K_M (~9.1 GB).
- **The card’s 524,288-token context.** The notebook caps context at **8,192** tokens, as in the GGUF llama.cpp example.
- **Compiling llama.cpp on Colab.** CUDA source builds on a free T4 repeatedly disconnect the runtime (see [PR #82](https://github.com/donvito/notebooks/pull/82)). This notebook unpacks the official CUDA 12.8 tarball for **b12847**.
- **llama.cpp older than b12847.** Those binaries do not know architecture `minicpm5_moe`.
- **Vision.** This checkpoint is text generation. For MiniCPM vision / OCR in this repo, use the MiniCPM-V 4.7 and MiniCPM-OCR notebooks.

## Running it on a free Colab T4

Pick a T4 GPU. Default weights are **Q4_K_M** (~9.1 GB). The server is official ggml-org `llama-server` (`-ngl 99`, `-fa on`, `--min-p 0`, `-c 8192`, `--jinja`). Expected used VRAM is about **9–11 GB** on 15 GB (weights plus KV and compute buffers). llama.cpp’s default `min_p=0.05` can cause repetition, so the GGUF card sets `min_p=0`.

Thinking is on by default. Non-thinking requests pass `chat_template_kwargs: {"enable_thinking": false}`. Sampling from the GGUF README: thinking `temperature=1.0`, `top_p=0.95`, `min_p=0.0`; non-thinking `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`.

Public Hub repo — cancel any `HF_TOKEN` prompt.

## What the notebook demos

- GPU / VRAM check (`torch.cuda.is_available()`, device name, free VRAM).
- Official llama.cpp **b12847** CUDA 12.8 `llama-server` (no compile).
- `huggingface_hub` download of only the Q4_K_M GGUF.
- Non-thinking chat / writing.
- Thinking-mode math, with the reasoning trace printed separately from the final answer.
- A mock `get_weather` tool-calling loop.
- Stop the server and free VRAM.

## Links

- Model card: [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
- GGUF: [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)
- Source post: [x.com/OpenBMB](https://x.com/OpenBMB/status/2128481966773452987)
- llama.cpp guide: [docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md)
- License: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Notebook: [`colab/MiniCPM5-15B-A2.5B-GGUF-llamacpp.ipynb`](../colab/MiniCPM5-15B-A2.5B-GGUF-llamacpp.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/MiniCPM5-15B-A2.5B-GGUF-llamacpp.ipynb)
- Related: [Inkling 2 Mini UD-Q3 GGUF](Inkling-2-Mini-UD-Q3-GGUF-llamacpp.md), [Ternary Bonsai 2 4B](Ternary-Bonsai-2-4B-llamacpp.md)
