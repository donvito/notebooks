# T-Decision-1 0.8B option decisions

[`t-tech/T-Decision-1-0.8B`](https://huggingface.co/t-tech/T-Decision-1-0.8B) is T-Tech’s Apache-2.0 Qwen3.5-0.8B decision model (~1.11B parameters including the vision encoder). Pass a state plus questions whose labels and criteria are in the request; it returns one label token and a probability for every supplied option. Russian and English. It is not a chat model.

## Use cases

- **Support-ticket routing** into queues you name in the request, with per-option probabilities and a confidence threshold you tune on your own data (the card says to tune cutoffs on a validation set).
- **Yes/no policy checks** (`noul`) plus a `choice` action and a `score` rubric over the same case, without retraining when the policy text changes.
- **Russian or English** tickets and instructions (the card trains and evaluates both).
- **Image-grounded choices** when the state includes a chart or photo. The card sends images as inline `data:image/...;base64` URLs.

## Not a good fit for

- **Writing a reply or an explanation.** The adapter scores option tokens at the first answer position; it does not generate text.
- **9B or 27B on a free T4.** Those checkpoints are on the Hub; this notebook does not load them.
- **High-stakes medical, legal, credit, or hiring calls without a human.** The card asks for extra training and oversight before industrial use.
- **Drop-in SGLang/vLLM serving.** The card’s H100 recipe uses bfloat16 and FlashAttention-3. This notebook is Transformers float16 on a T4.

## Running it on a free Colab T4

Pick a T4 GPU. Hub shard for 0.8B is **2.5 GB**. The card serves bfloat16; a T4 has no native BF16, so the notebook loads **float16** with **SDPA** (eager fallback). Do not install `flash-attn`, `flash-linear-attention`, or `causal-conv1d`. `config.json` records `transformers_version: 4.57.0.dev0`; Qwen3.5 needs transformers 5.x — the notebook installs `transformers>=5.17,<6`. Optional Hub IDs: [`T-Decision-1-2B`](https://huggingface.co/t-tech/T-Decision-1-2B) (~6.0 GB, fits T4 float16) and [`T-Decision-1-4B`](https://huggingface.co/t-tech/T-Decision-1-4B) (~10.8 GB, tight on 15 GB; skip the image demo). Peak VRAM on these short demos is an estimate, not a measured Colab run.

## What the notebook demos

- GPU check and load of 0.8B.
- Support-ticket routing with option probabilities and a demo confidence threshold.
- The card’s return-policy yes/no example.
- The card’s Russian billing/shipping example.
- The card’s chart image (`assets/visual-example-ru.png`).

## Links

- Model card: [t-tech/T-Decision-1-0.8B](https://huggingface.co/t-tech/T-Decision-1-0.8B)
- Blog: [T-Decision-1](https://huggingface.co/blog/t-tech/t-decision-1)
- Collection: [t-tech/t-decision-1](https://huggingface.co/collections/t-tech/t-decision-1)
- Source post: [x.com/BitSharC](https://x.com/BitSharC/status/2127734479024247124)
- Notebook: [`colab/T-Decision-1-0.8B-option-decisions.ipynb`](../colab/T-Decision-1-0.8B-option-decisions.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/T-Decision-1-0.8B-option-decisions.ipynb)
- Related: [d1-2B](d1-2B-inference-decisions.md), [IOTA Decide 4B](IOTA-Decide-4B-typed-decisions.md), [THX-01](THX-01-decision-routing.md)
