# NVIDIA Nemotron Labs Dory2.0 4B (looped reasoning)

[`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) is NVIDIA's **Dory2.0 4B** looped language model (22 December 2026, [OpenMDW-1.1](https://openmdw.ai/license/1-1/), ungated, commercial use allowed). Hub metadata: **4,116.2M** parameters, `model_type` **`dory2`** (`Dory2ForCausalLM`). Hybrid **Gated DeltaProduct** linear attention + full attention; **14 input**, **24 shared recurrent**, **14 output** layers. The shared block runs **k = 1..4** times per token (more loops = more compute per token, same weights). English text; context up to **256K**. This notebook is chat, one math question, and a short coding task on a free Colab T4.

## Use cases

- **A small looped checkpoint when you want to spend more compute per token instead of loading a bigger model.** The card: one checkpoint serves different compute budgets by changing the loop count. Their recommended starting point is **two loops**.
- **Short English chat, a reasoning question, and a small coding snippet** on a laptop-class GPU. Sampling on the card is **temperature 1.0** and **top_p 0.95**.
- **Trying the official GGUF on llama.cpp** (`alias dory`) when you cannot run the card's Hopper/Blackwell vLLM recipe.

## Not a good fit for

- **Per-request loop count.** That extra body field (`vllm_xargs.num_loops`) is **vLLM-only**. llama.cpp sets `dory2.num_loops` when the server starts.
- **A released Transformers `from_pretrained`.** The BF16 repo has no `modeling_*.py`. Native `dory2` support is [huggingface/transformers#52465](https://github.com/huggingface/transformers/issues/52465), not a released version.
- **vLLM, NVFP4, or FlashAttention on a T4.** The card's vLLM command uses **bfloat16** and **FLASH_ATTN** on Hopper/Blackwell. NVFP4 is a separate Hub repo for vLLM / Blackwell. T4 is `sm_75`: no native bf16, no FA2.
- **Official ggml-org llama.cpp releases.** `dory2` is still a draft PR ([ggml-org/llama.cpp#32766](https://github.com/ggml-org/llama.cpp/pull/32766)). Until it lands, the card builds [`shan18/llama.cpp`](https://github.com/shan18/llama.cpp) `nemotron-academia` at `c7a2009584dce855eb7dece379010e89f1ceb521`.
- **The 256K context or NVIDIA's published score table.** Demos stay at **4,096** tokens. This notebook does not rerun AIME, SWE-bench, or the other card numbers.

## Running it on a free Colab T4

Pick a T4 GPU (*Runtime > Change runtime type > T4 GPU*). A free T4 has about **15 GB** VRAM, about **12.7 GB** host RAM, and **2 vCPU**.

Official GGUF is **BF16, 8.2 GB**. This notebook compiles **CUDA `sm_75` only** (`llama-server` + `llama-quantize`), downloads that official file, and quantizes it to **`Q4_K_M`** (~2.7 GB). Optional **`Q8_0`** (~4.4 GB) is closer to BF16 and still fits. Do not serve the 8.2 GB BF16 GGUF as the T4 default. `-fa off`. Context **4,096**. Loop count **2** with **last-loop** KV caching. Expected peak VRAM is an estimate around **4–7 GB** of 15 GB, not a measured Colab run. First run also pays for the one-arch CUDA compile plus the 8.2 GB download and CPU quantize (aim under 20 minutes). Public Hub repos — cancel any `HF_TOKEN` prompt.

## What the notebook demos

- GPU / VRAM check (`torch.cuda.is_available()`, device name, free VRAM).
- Card-pinned llama.cpp CUDA build (`sm_75` only; no compile of every arch).
- `llama-quantize` of NVIDIA's official BF16 GGUF to Q4_K_M.
- `llama-server` (alias `dory`, two loops, last-loop KV, `-fa off`).
- Short chat (thinking off).
- `What is 17 * 23?` with thinking on (the card's example question).
- A short iterative Fibonacci function (thinking off).
- Stop `llama-server`.

## Links

- Model card: [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
- GGUF: [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF)
- NVFP4: [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4)
- Blog: [Dory2.0 4B: A Looped Language Model That Teaches Itself](https://research.nvidia.com/labs/nemotron/dory2.0/)
- Paper: [arXiv:2610.12582](https://arxiv.org/abs/2610.12582)
- llama.cpp PR: [ggml-org/llama.cpp#32766](https://github.com/ggml-org/llama.cpp/pull/32766)
- Source post: [x.com/imSAcharya](https://x.com/imSAcharya/status/2135509573327097870)
- License: [OpenMDW-1.1](https://openmdw.ai/license/1-1/)
- Notebook: [`colab/Dory2.0-4B-looped-reasoning.ipynb`](../colab/Dory2.0-4B-looped-reasoning.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Dory2.0-4B-looped-reasoning.ipynb)
- Related: [ARLoop-1.2B looped transformer](ARLoop-1.2B-looped-transformer.md), [Nanbeige4.3-3B agentic chat and tools](Nanbeige4.3-3B-agentic-chat-tools.md), [Atlantic Lite 4B GGUF llama.cpp](Atlantic-Lite-4B-GGUF-llamacpp.md), [Nemotron-Labs Sigma distill-spec 3B](Nemotron-Labs-Sigma-distill-spec-3B-self-speculative-diffusion.md)
