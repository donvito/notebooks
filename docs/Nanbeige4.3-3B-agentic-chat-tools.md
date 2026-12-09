# Nanbeige4.3-3B agentic chat and tools

[`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is Nanbeige Lab / BOSS Zhipin’s compact **text** agentic model: **4.17B total parameters** (**3B non-embedding**), Apache 2.0, ungated. It is a **Looped Transformer** built on [`Nanbeige4.2-3B`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B), on-policy distilled from [`Nanbeige4.3-33B`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) and then RL. The card positions it for **coding, tool use, office work, deep research, and reasoning**, with a **512K** (524,288-token) context. This notebook is chat, a mock tool-calling loop, and a short structured-writing turn on a free Colab T4.

The official announcement reports an **Artificial Analysis Intelligence Index of 15** (described there as #1 open-weights under 20B). That figure is from the [announcement](https://x.com/nanbeige/status/2130603795818389678), not a measurement from this notebook.

## Use cases

- **Short on-box chat with a fast non-thinking mode.** `enable_thinking` defaults to `True`. Set `enable_thinking=False` so the template skips the `<think>` trace. The card says that non-thinking mode is for low-latency local workflows.
- **Mock tool-calling loops before you wire real APIs.** Passing a `tools` list enables the tool-use template. The card recommends `tool_call_format="xml"` (`json` is also supported). The notebook parses XML calls, runs fake Python functions, and feeds `role="tool"` results back.
- **Office-style structured writing.** The card lists professional office work among the target jobs. Demo 3 asks for a short JSON summary of a memo so you can see parseable keys, not a 512K research session.
- **An Apache-2.0 3B alternative** to the LFM3-1.7B / Granite 4.2 3B / Spark-X2.6 chat-and-tools notebooks in this repo when you want Nanbeige’s looped 3B checkpoint.

## Not a good fit for

- **Vision, audio, or images.** The checkpoint is **text-only**. The chat template tells the model it cannot process image / video / audio inputs.
- **A full 512K context on a T4.** Native context is 524,288 tokens. A T4 KV cache cannot hold that on top of ~8.4 GB of float16 weights. Demos stay at 256–1024 new tokens.
- **Long thinking traces on a free T4.** Thinking is on by default and can run for many tokens. The card’s chat `max_new_tokens` is 131,072; agentic is 65,536. This notebook uses non-thinking for most demos and one short thinking turn with a capped budget.
- **FlashAttention-2 or native bfloat16 on this GPU.** T4 is `sm_75`. Hub `config.json` stores `torch_dtype: bfloat16`. Load float16 and SDPA / eager.
- **Skipping `trust_remote_code` or the transformers pin.** The checkpoint is `NanbeigeForCausalLM` via `auto_map` (`modeling_nanbeige.py`, `configuration_nanbeige.py`). `config.json` records `transformers_version: 4.51.1`.

## Running it on a free Colab T4

Pick a T4 GPU (*Runtime > Change runtime type > T4 GPU*). Pin **`transformers==4.51.3`** (the Hub `config.json` / `generation_config.json` record **4.51.1** / **4.51.0**) and upgrade **`protobuf>=7.36.1`**. Current Colab ships protobuf 6.x; SentencePiece’s generated `sentencepiece_model.proto` is gencode 7.36.1, so a 6.x runtime raises `VersionError` on the slow tokenizer. If that error remains after the install cell, *Restart session* so the 7.x runtime is the one imported. Load with `trust_remote_code=True`. The card’s tokenizer call is `AutoTokenizer.from_pretrained(..., use_fast=False, trust_remote_code=True)` — this is a LlamaTokenizer with a SentencePiece model.

Do not copy `torch_dtype="auto"` on a T4: that follows the stored bfloat16. This notebook loads **float16** (~8.4 GB of weights; two safetensors shards, 5.0 GB + 3.3 GB) with **SDPA**, then **eager**. Estimated peak with short contexts is about **10–11 GB**. 4-bit bitsandbytes is the fallback if float16 OOMs. Do not install `flash-attn`.

`config.json` sets `use_cache: false` (`num_loops: 2`). The notebook keeps cache off so the two loop passes do not share one KV slot per physical layer.

Sampling follows the card: **reasoning / chat** `temperature=0.6`, `top_p=0.95`, `top_k=20`; **agentic / tool-use** `temperature=1.0`, `top_p=0.95`. `enable_thinking=False` for the main demos; `preserve_thinking=True` on the tool-use turns (the card recommends that for multi-turn tool use, office tasks, and code-agent workflows).

Optional GGUF weights: [`Nanbeige/Nanbeige4.3-3B-GGUF`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF). This notebook does not install llama.cpp.

## What the notebook demos

- GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Load Nanbeige4.3-3B in float16 (SDPA, then eager; 4-bit fallback).
- Non-thinking chat: the card’s “Which number is bigger, 9.11 or 9.8?” (`enable_thinking=False`).
- One short thinking turn with a capped `max_new_tokens` (inspect / strip `<think>`).
- A mock `get_weather` / `calculator` tool loop with `tool_call_format="xml"`.
- A short JSON writing / summarization turn with expected keys.
- Cleanup (`del model`, `gc`, `torch.cuda.empty_cache`).

## Links

- Model card: [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
- GGUF: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
- Teacher: [Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)
- Base: [Nanbeige/Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B)
- Source post: [x.com/nanbeige](https://x.com/nanbeige/status/2130603795818389678)
- License: [Apache 2.0](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
- Notebook: [`colab/Nanbeige4.3-3B-agentic-chat-tools.ipynb`](../colab/Nanbeige4.3-3B-agentic-chat-tools.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Nanbeige4.3-3B-agentic-chat-tools.ipynb)
- Related: [Granite 4.2 3B chat and tools](granite-4.2-3b-chat-tools.md), [LFM3-1.7B chat and tools](LFM3-1.7B-chat-tools.md), [Spark-X2.6-4B on-device agent](Spark-X2.6-4B-on-device-agent.md), [BotPsy-0.8B tool-calling assistant](BotPsy-0.8B-tool-calling-assistant.md)
