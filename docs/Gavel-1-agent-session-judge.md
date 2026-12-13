# Gavel-1 agent-session judge

[`grafanalabs/gavel-1-flash`](https://huggingface.co/grafanalabs/gavel-1-flash) is Grafana Labs’ 5B Apache-2.0 judge for AI agent sessions (a fine-tune of [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3); 4.67B parameters including the vision encoder). It reads one captured session (user requests, agent messages, tool calls, and results) and returns probabilities for **fail / partial / pass**. It has no language-model head and generates no text. The same notebook can swap in [`grafanalabs/gavel-1-nano`](https://huggingface.co/grafanalabs/gavel-1-nano) (2B, Apache-2.0). The Nano card: it is **not a reliable pass or fail judge**.

## Use cases

- **Quality monitoring of captured agent sessions.** Score a Grafana Agent Observability-style transcript (`User:` / `Agent:` / `Tool:` lines, including `Call "tool.name" ["id"]` and `Result ["id"]`) with one `outcome` score question. The cards: use the instructions and criteria **word for word**.
- **Choosing which sessions a person should review.** The Flash card’s pass rule is P(pass) ≥ 0.5. Flash is not a standalone gate: score a sample of your own labelled sessions, look at missed failures and false alarms, and choose a threshold from them.
- **A cheaper first pass with Nano** when speed matters more than catching every failure. The Nano card: it passes 45% of bad Grafana JudgeBench sessions; use Flash when you need a judge.

## Not a good fit for

- **Writing a verdict, a summary, or chat.** Neither checkpoint generates text.
- **A production pass/fail gate without your own labelled sample.** Flash passes 27% of bad JudgeBench sessions and fails 9% of good ones. Nano passes 45% of bad sessions. Probabilities are not calibrated for your traffic.
- **Checking facts the session does not contain.** The models judge only captured evidence. They do not run tools.
- **Images, other question types, `fast=True`, or `mode="isolated"`.** Grafana Labs tested text only, one question per request, Flash `fast=False` and `mode="separate"`. Locate questions raise a `RequestError` on Flash (the adapter is not included).
- **Gavel-1 27B.** That checkpoint is not part of the open-weight release.

## Running it on a free Colab T4

Pick a T4 GPU. A free T4 has about 15 GB of VRAM, compute capability 7.5: **no native bfloat16** and **no FlashAttention 2**. Both cards ship BF16. The notebook loads **float16**.

Flash Hub shards are about **9.1 GB** (card: weights 8.6 GiB). Full 32,768-token context needs about 18 GiB in BF16 — too big for a T4. These demos are short sessions. Expected peak VRAM is an estimate around **10–12 GB** of 15 GB, not a measured Colab run. Nano weights are 4.1 GiB (Hub shard ~4.4 GB); free Flash before loading Nano.

Do not `pip install` Flash’s `source/` package (`torch==2.14.0`). Put `source/src` on `sys.path`, same as the Flash card, and pin `revision=`. Do not install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. Keep Colab’s torch. Official Flash `Decider` hardcodes CUDA bfloat16; the notebook patches the backbone load to float16. Nano’s `modeling_d3.py` refuses `dtype=float16`; the same backbone patch is used, and the readout stays float32 as the Nano card specifies.

Public weights; no Hugging Face token.

## What the notebook demos

- Check the T4 and pick float16.
- Load Gavel-1 Flash via `pplx_decider.Decider.from_pretrained(..., locate=False, fast=False)`.
- Judge three short sessions with the cards’ outcome question: the Flash card’s passing example, the card’s contradicting-answer fail variant, and a hand-written partial (work done, second deliverable blocked). Print fail / partial / pass probabilities.
- Optionally free Flash, load Nano with `trust_remote_code=True`, run the same sessions, and compare. The Nano card’s caveat is printed in that cell.

## Links

- Flash card: [grafanalabs/gavel-1-flash](https://huggingface.co/grafanalabs/gavel-1-flash)
- Nano card: [grafanalabs/gavel-1-nano](https://huggingface.co/grafanalabs/gavel-1-nano)
- Source post: [x.com/ChinnarajaAi](https://x.com/ChinnarajaAi/status/2131939734381289499)
- Notebook: [`colab/Gavel-1-agent-session-judge.ipynb`](../colab/Gavel-1-agent-session-judge.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/Gavel-1-agent-session-judge.ipynb)
- Related: [pplx-decider-flash vs d1-3B](pplx-decider-flash-v1.2-vs-d1.md), [ARC 1.0](ARC-1.0-agent-model-router.md), [T-Decision-1 0.8B](T-Decision-1-0.8B-option-decisions.md), [d1-2B](d1-2B-inference-decisions.md)
