# MolmoWeb2 4B visual web agent

[`allenai/molmoweb2_4B`](https://huggingface.co/allenai/molmoweb2_4B) is Ai2’s final (RL) 4B visual web agent ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)): a fine-tune of [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (`Qwen3_5ForConditionalGeneration`, image-text-to-text). Hub weights are one **9.1 GB** bfloat16 shard. Given a natural-language task and a screenshot of the current page, it emits a short thought plus one `computer_use` tool call (click, type, scroll, visit URL, …) with coordinates on a **0–1000** grid. This notebook only loads the 4B checkpoint; 9B and 27B are out of scope.

The [card](https://huggingface.co/allenai/molmoweb2_4B) reports 89.1 WebVoyager, 60.3 Online-Mind2Web (GPT-6 Luna judge), 62.4 DeepShop, 34.2 WebTailBench2 outcome, 30.5 Odysseys perfect, and a 94.6% refusal rate on WebTailBench-Refusals. Those are the card’s figures, not a measurement from this notebook.

## Use cases

- **Inspect the next web action** from a screenshot and a single instruction (search a jobs board, open a careers page, start a shopping query) without wiring Playwright. The card’s typical tasks are information seeking, shopping, and form filling.
- **Grounded click / type / scroll smoke tests** on a 0–1000 grid before you attach the [allenai/molmoweb](https://github.com/allenai/molmoweb) harness. Pixel conversion is `x/1000 * width`, `y/1000 * height`.
- **A T4-sized Apache-2.0 web-agent checkpoint** next to [Mage-VL-Cowork](Mage-VL-Cowork-computer-use-agent.md) (desktop + bash) and [NorthCUA-Nano](NorthCUA-Nano-computer-use-agent.md) (9B, 4-bit). MolmoWeb2-4B is browser-only and does not read new tool definitions from the prompt.

## Not a good fit for

- **Executing actions or a live browser loop.** This notebook prints and draws the predicted action. The card’s harness (vLLM + Playwright / Browser Use / Browserbase) is the path that actually clicks.
- **Login, payments, or credentials.** Those flows were not a training focus. The card says not to give the agent credentials or payment details.
- **Open-ended coding, desktop apps, or terminals.** Out of scope on the card. Use a coding-agent notebook or Mage-VL-Cowork if you need bash.
- **Multi-turn chat with follow-up user input.** Trained on single-instruction tasks. Multi-step errors compound on the live web.
- **The 9B / 27B checkpoints, or the card’s 16–24 GB bf16 vLLM serving row, on a free T4.**

## Running it on a free Colab T4

Pick a T4 GPU. Pin `transformers==5.6.0` (`config.json` records that version). **Do not reinstall Colab’s CUDA torch or torchvision** (`Qwen3VLProcessor` imports torchvision). Do **not** install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. On 5.6.0, `apply_chat_template(tokenize=True)` needs typed content blocks (`[{"type": "text", "text": "molmoweb"}]`); a plain string system message raises `TypeError`. Load **float16 + SDPA** (eager if SDPA refuses Qwen3.5’s hybrid stack). First run downloads **9.1 GB**. Cap screenshots at the card’s **1280×720** eval viewport; `max_new_tokens=1024`, `temperature=0.7`, `top_p=0.8` (card Quick Start). The card’s vLLM serving table lists 16–24 GB GPU memory at `--max-model-len 65536` on an H100 — that is not this notebook. Qwen3.5 gated-delta layers can overflow in fp16; `FORCE_FLOAT32` reloads in float32 (~18 GB) and will not fit ~15 GB. GitHub’s vLLM path uses transformers **5.18.0** (and says 5.25 fails to start the server).

## What the notebook demos

- Load MolmoWeb2-4B (float16, SDPA then eager).
- Three public webpage screenshots from the official Space (Amazon Jobs, Ai2 careers, Fiverr), each with a task.
- Print thought + parsed `computer_use` action; draw predicted click coordinates; print timing and peak VRAM.
- One mid-episode user turn (URL + last-action observation). No live browser.

## Links

- Model card: [allenai/molmoweb2_4B](https://huggingface.co/allenai/molmoweb2_4B)
- Source post: [x.com/allen_ai](https://x.com/allen_ai/status/2128163475713106245)
- Blog: [huggingface.co/blog/allenai/molmoweb2](https://huggingface.co/blog/allenai/molmoweb2)
- Code: [github.com/allenai/molmoweb](https://github.com/allenai/molmoweb)
- Demo: [molmoweb.allen.ai](https://molmoweb.allen.ai/)
- Paper: [allenai.org/papers/molmoweb2](https://allenai.org/papers/molmoweb2)
- Space: [hugging-apps/molmoweb2-4b](https://huggingface.co/spaces/hugging-apps/molmoweb2-4b)
- Notebook: [`colab/molmoweb2-4b-web-agent.ipynb`](../colab/molmoweb2-4b-web-agent.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/molmoweb2-4b-web-agent.ipynb)
- Related: [Mage-VL-Cowork](Mage-VL-Cowork-computer-use-agent.md), [NorthCUA-Nano](NorthCUA-Nano-computer-use-agent.md)
