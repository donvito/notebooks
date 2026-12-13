# Kanana-2-o 1.3B omni vision and speech

[`kakaocorp/kanana-2-o-1.3b`](https://huggingface.co/kakaocorp/kanana-2-o-1.3b) is Kakao’s compact omnimodal model (Kanana Open License): **text, image, and audio in, text out**. Total size is **about 1.53B** parameters ([kanana-2-1.3b-instruct](https://huggingface.co/kakaocorp/kanana-2-1.3b-instruct) **1.29B** + [kanana-2-vision-encoder-tiny](https://huggingface.co/kakaocorp/kanana-2-vision-encoder-tiny) **98.7M** + [kanana-2-audio-encoder-tiny](https://huggingface.co/kakaocorp/kanana-2-audio-encoder-tiny) **122M**, plus small projectors). Korean and English. Weights are public (not gated). Released **2026-12-11**.

## Use cases

- **One small Korean/English checkpoint that can see a document and hear a clip.** The card lists general chat, image and document understanding (including OCR), speech recognition, spoken question answering, Korean↔English speech translation, and tool calling from typed or spoken requests.
- **Document OCR and visual Q&A on a T4.** The card’s image examples are visual QA and “read all visible text.” This notebook uses the bundled Transformers remote code (`trust_remote_code=True`) rather than standing up the card’s vLLM server.
- **English (or Korean) transcription of a short clip** with a text prompt such as the card’s “Recognize the speech and give me the transcription.” The card also describes multi-speaker ASR (up to 7 speakers, 20 minutes, with speaker labels and timestamps) and streaming STT/translation; those need longer audio or the vLLM `--strm` plugin, not this short T4 smoke.

## Not a good fit for

- **Apache/MIT-only deployments.** Hub tag is `license: other` (`license_name: kanana-open-license`). Read the [Kanana Open License](https://huggingface.co/kakaocorp/kanana-2-o-1.3b/blob/main/LICENSE).
- **Languages other than Korean and English.** The card says those have not been evaluated and may be poor.
- **Speech output, video, medical/legal/high-stakes use, or identifying people.** Text out only. Remote `processing.py` rejects video. The card lists those limits explicitly.
- **A production OpenAI-compatible server, streaming captions, or speculative decoding.** The card’s documented serving path is **vLLM 0.34** plus the bundled plugin (`requirements.txt` pins `vllm[audio]==0.34.0`, `torch==2.14.0`, `transformers==5.22.2`). W4A16 and DFlash2 draft weights live on the `w4a16` and `dflash2` branches. This notebook does not install vLLM.

## Running it on a free Colab T4

Pick a T4 GPU (*Runtime > Change runtime type > T4 GPU*). Hub `config.json` stores **bfloat16**; T4 (`sm_75`) has **no native bfloat16** and **no FlashAttention-2**. Load **float16** with **SDPA** (eager if SDPA fails). **Pin `transformers==5.5.4`** (Hub `config.json` `transformers_version`). Newer transformers pass a `cache` kwarg into `generate()` that remote `modeling.py` `_check_extra_kwargs` rejects. The serving pin `transformers==5.22.2` is for vLLM, not this notebook. `auto_map` points `AutoModelForCausalLM` / `AutoModelForImageTextToText` at `modeling.Kanana2OForConditionalGeneration` and `AutoProcessor` at `processing.Kanana2OProcessor` — pass `trust_remote_code=True`. Audio must already be **16 kHz** mono (`feature_extractor_config.json`). Expected VRAM is **~4 GB** in float16 (1.53B × 2 bytes ≈ 3.1 GB weights in `model.safetensors`; estimate, not a measured Colab number). Do not reinstall Colab’s CUDA torch to match the card’s `torch==2.14.0` pin. Do not install `flash-attn`.

## What the notebook demos

- GPU check and a float16 + SDPA/eager load of `kakaocorp/kanana-2-o-1.3b`.
- Image + text OCR on a public SROIE receipt (card-style “Read all visible text”).
- English speech transcription on a public LibriSpeech dummy clip.
- A short Korean text summary from the card’s meeting-note example.
- Cleanup (`del model`, `gc`, `torch.cuda.empty_cache`).

## Links

- Model card: [kakaocorp/kanana-2-o-1.3b](https://huggingface.co/kakaocorp/kanana-2-o-1.3b)
- Blog: [tech.kakao.com/posts/853](https://tech.kakao.com/posts/853)
- Source post: [x.com/aisourcenow](https://x.com/aisourcenow/status/2131171691569283478)
- License: [Kanana Open License](https://huggingface.co/kakaocorp/kanana-2-o-1.3b/blob/main/LICENSE)
- Notebook: [`colab/kanana-2-o-1.3b-omni-vision-speech.ipynb`](../colab/kanana-2-o-1.3b-omni-vision-speech.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/kanana-2-o-1.3b-omni-vision-speech.ipynb)
- Related: [LFM3-Omni-2B](LFM3-Omni-2B.md), [Kanana-2-v-decide typed decisions](Kanana-2-v-decide-typed-decisions.md), [Cohere Transcribe 2.0 Nano](cohere-transcribe-2.0-nano-multilingual-asr.md)
