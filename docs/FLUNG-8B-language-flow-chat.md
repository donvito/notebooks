# FLUNG 8B language flow chat

[`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b) is Black Forest Labs' first language flow model: 7.9B parameters (9.0B including embeddings), trained from scratch on about 1T open-source tokens and post-trained for chat. Instead of one token at a time, it drafts a 128-token block as noise and refines the whole block in parallel. Released 4 Dec 2026 with [Towards Training Your Language Flow Model from Scratch](https://arxiv.org/abs/2612.06003) as a **non-commercial research artifact** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Public, not gated. `trust_remote_code=True` is required.

## Use cases

- **Learn how flow / diffusion-style text generation works** on a chat model: a 128-token block starts as Gaussian noise and is denoised in parallel, rather than emitted token by token.
- **Compare sampler steps vs wall time on a free T4.** The card reports 4.8 tokens per forward pass with the default sampler (64 steps + early stop) and 6.5 at 32 steps with early stop. The notebook times both on the same prompt so you can see the trade-off; those tok/fwd figures are from the card, not this Colab.
- **Smoke-test the official `generate_chat` API** (`AutoModel`, Qwen3 chat template, overridable `steps` / `stable_stop` / `temperature` / `top_p` / `seed`) without a multi-GPU box.

## Not a good fit for

- **Commercial use or production deployment.** The card states this explicitly. The licence is CC BY-NC 4.0.
- **Full bf16 weights on a free T4.** The Hub file is a single 18.1 GB `model.safetensors`. A T4 has about 15 GB of VRAM; Colab host RAM is about 12.7 GB.
- **Non-English work.** The card: trained mostly on English text and code; other languages are not evaluated.
- **Reproducing the paper's math / code / IFEval / MT-Bench table on Colab.** Those scores are from the card (mean of 3 seeds; MT-Bench judged by GPT-4.1). This notebook is a short smoke test with `max_new_tokens` capped at 256.
- **A next-token chat-with-tools assistant.** For ordinary autoregressive chat on a T4 see [LFM3-1.7B chat and tools](LFM3-1.7B-chat-tools.md) or [Granite 4.2 3B chat and tools](granite-4.2-3b-chat-tools.md).

## Running it on a free Colab T4

Pick a T4 GPU (*Runtime > Change runtime type > T4 GPU*). Load **4-bit NF4** with **float16 compute** via bitsandbytes (`bnb_4bit_compute_dtype=torch.float16`, double quant, `device_map="cuda:0"`, `low_cpu_mem_usage=True`). Skip embeddings, the vocab output head, input projection, time / noise MLPs, the flow-map velocity head, self-conditioning, and norms (`llm_int8_skip_modules`); block attention and MLP Linears are quantized. Estimated **~6–8 GB** after load — from the 7.9B Linear params at 4-bit plus skipped modules in float16, **not a measured Colab number**. 8-bit with the same skip list is the fallback if 4-bit fails.

Pin `transformers==4.57.6` (the version the card tested). `AutoModel` (not `AutoModelForCausalLM`). `trust_remote_code=True`. Remote `generate_chat` opens CUDA bfloat16 autocast; a T4 emulates that and is slower. Attention is SDPA inside the Hub file. Do not install `flash-attn`. First run downloads about 18.1 GB. Keep `max_new_tokens` at 256 for Run All.

## What the notebook demos

- Early GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Pin transformers 4.57.6, bitsandbytes, accelerate.
- Load FLUNG 8B in 4-bit NF4 (8-bit fallback).
- The card's train-time math question with the default sampler (64 steps, early stop n=4).
- The same prompt at 32 steps vs default, with wall time and tokens/sec.
- A short code / instruction-following prompt.
- Cleanup (`del model`, `gc`, `torch.cuda.empty_cache`).

## Links

- Model card: [black-forest-labs/flung-8b](https://huggingface.co/black-forest-labs/flung-8b)
- Paper: [Towards Training Your Language Flow Model from Scratch](https://arxiv.org/abs/2612.06003) (arXiv:2612.06003)
- Source post: [x.com/bfl_ai](https://x.com/bfl_ai/status/2128910226787344455)
- Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- Notebook: [`colab/FLUNG-8B-language-flow-chat.ipynb`](../colab/FLUNG-8B-language-flow-chat.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/FLUNG-8B-language-flow-chat.ipynb)
- Related: [Nemotron-Labs-Sigma distill-spec 3B](Nemotron-Labs-Sigma-distill-spec-3B-self-speculative-diffusion.md) (continuous diffusion LM, block draft + AR verify), [LFM3-1.7B chat and tools](LFM3-1.7B-chat-tools.md), [Granite 4.2 3B chat and tools](granite-4.2-3b-chat-tools.md), [ARLoop-1.2B](ARLoop-1.2B-looped-transformer.md) (`custom_code` T4 LM)
