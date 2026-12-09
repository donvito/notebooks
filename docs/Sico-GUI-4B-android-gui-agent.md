# Sico-GUI-4B Android GUI agent

[`microsoft/Sico-GUI-4B`](https://huggingface.co/microsoft/Sico-GUI-4B) is Microsoft Sico’s 4B Android GUI agent ([MIT](https://huggingface.co/microsoft/Sico-GUI-4B); also subject to the [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) base license). It is a LoRA SFT of Qwen3.5-4B (rank 16) over seven rounds of data–model co-evolution. It looks at a screenshot plus the task and previous-step summaries, then emits a reasoning block, a step summary, and one `<tool_call>` JSON action (tap, type, scroll, navigate, answer) with coordinates on a **[0, 1000]** grid. The [card](https://huggingface.co/microsoft/Sico-GUI-4B) reports **54.3%** AndroidWorld task success versus **37.4%** for the Qwen3.5-4B base (mean of three runs). This notebook is a safe single-step demo: synthetic PIL phone screens only; predicted actions are drawn, nothing is executed.

## Use cases

- **Inspect the next Android action** from a natural-language instruction and a screenshot (turn on Bluetooth, type a search query) without wiring ADB. The card’s primary jobs are automating tasks in Android apps — setting up device features, entering and editing content, and retrieving information — plus research on GUI agents and self-evolving training.
- **Grounded click / type smoke tests** on the harness 0–1000 grid before you attach the [Sico-GUI harness](https://github.com/microsoft/Sico/tree/main/evolution/model-evolver/sico-gui). Pixel conversion is `x/1000 * width`, `y/1000 * height`.
- **A T4-sized MIT Android GUI checkpoint** next to [MolmoWeb2-4B](molmoweb2-4b-web-agent.md) (browser), [Mage-VL-Cowork](Mage-VL-Cowork-computer-use-agent.md) (desktop + bash), and [NorthCUA-Nano](NorthCUA-Nano-computer-use-agent.md) (9B, 4-bit). Sico-GUI-4B is Android-only.

## Not a good fit for

- **Executing actions or a live phone loop.** This notebook prints and draws the predicted action. The card’s harness (vLLM + ADB) is the path that actually taps.
- **Desktop, web, or non-Android platforms.** Out of scope on the card.
- **Devices with real accounts, personal data, or payments, without a human watching.** The card lists that as out of scope and warns the model may follow malicious instructions in screenshots.
- **High-stakes domains** (legal, health, financial) where a wrong tap could cause harm.
- **The 0.8B / 2B / 9B checkpoints, or the card’s vLLM 0.24.0 bf16 serving recipe, on a free T4.**

## Running it on a free Colab T4

Pick a T4 GPU. Pin `transformers==5.12.1` (`config.json` and the card’s reported vLLM stack). **Do not reinstall Colab’s CUDA torch or torchvision** (`Qwen3VLProcessor` imports torchvision). Do **not** install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. Load **float16 + SDPA** (eager if SDPA refuses Qwen3.5’s hybrid stack). First run downloads **~9.1 GB**. `max_new_tokens=512`, greedy (`temperature=0`), `enable_thinking=True`. If float16 overflows ~15 GB or `generate` returns NaNs/garbage, set `FORCE_4BIT = True` (NF4, compute dtype float16). The card’s vLLM path is **0.24.0 + Transformers 5.12.1** on a GPU that can hold 4B in bf16 — that is not this notebook.

## What the notebook demos

- Load Sico-GUI-4B (float16, 4-bit fallback).
- Synthetic Settings screen, task “Turn on Bluetooth”: parse `<tool_call>` JSON, assert a tap whose 0–1000 coordinate falls in the Bluetooth row.
- Synthetic search app: assert a tap on the search box or `input_text` containing the query.
- Multi-step user text with previous-step summaries; draw the predicted point. Nothing is executed.

## Links

- Model card: [microsoft/Sico-GUI-4B](https://huggingface.co/microsoft/Sico-GUI-4B)
- Family: [Sico-GUI collection](https://huggingface.co/collections/microsoft/sico-gui-6b1266389a3bc20e7a9c1de4) (0.8B / 2B / 4B / 9B)
- Harness: [evolution/model-evolver/sico-gui](https://github.com/microsoft/Sico/tree/main/evolution/model-evolver/sico-gui)
- Paper: [sico-gui.pdf](https://github.com/microsoft/Sico/blob/main/docs/papers/sico-gui.pdf)
- Source post: [x.com/StatsWire](https://x.com/StatsWire/status/2128816020370375142) (early announcement; no official Microsoft X post found)
- Notebook: [`colab/Sico-GUI-4B-android-gui-agent.ipynb`](../colab/Sico-GUI-4B-android-gui-agent.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Sico-GUI-4B-android-gui-agent.ipynb)
- Related: [MolmoWeb2-4B](molmoweb2-4b-web-agent.md), [Mage-VL-Cowork](Mage-VL-Cowork-computer-use-agent.md), [NorthCUA-Nano](NorthCUA-Nano-computer-use-agent.md)
