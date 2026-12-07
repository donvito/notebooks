# Cohere Transcribe 2.0 multilingual ASR

[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) is Cohere and Cohere Labs’ 2B FastConformer encoder-decoder ASR (Apache 2.0, Hub **2,147.3M** parameters). It transcribes 14 languages, detects the spoken language, returns word-level timestamps, and can emit verbatim or clean text. Weights are public (not gated). Native `transformers` on git main (`cohere_asr_v2`); no `trust_remote_code`. Audio is resampled to 16 kHz.

## Use cases

- **Accurate open English ASR** when the card’s Open ASR Leaderboard result (4.97% 9-set WER) is the reason to pick a 2B checkpoint over Nano.
- **Captions, dictation, and meeting notes** in the 14 trained languages, with optional clean mode that drops fillers.
- **Word timestamps** for subtitles or forced alignment, without a second aligner.

## Not a good fit for

- **The smallest download.** Use [`cohere-transcribe-2.0-nano-multilingual-asr.ipynb`](../colab/cohere-transcribe-2.0-nano-multilingual-asr.ipynb) when 450M is enough.
- **Streaming, diarization, or speech translation.** Pair diarization with [`Nemotron-3-Diarization.ipynb`](../colab/Nemotron-3-Diarization.ipynb).
- **Languages outside** ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh.
- **The Hugging Face ASR pipeline.** It does not build this model’s decoder prompt; use `apply_transcription_request`.

## Running it on a free Colab T4

Pick a T4 GPU. Install transformers from git main (PyPI 5.26.0 does not include `cohere_asr_v2` yet). Do not reinstall Colab’s CUDA torch. Checkpoint dtype is bfloat16 (`model.safetensors` 4.3 GB); this notebook loads **float16** + SDPA. Expected VRAM is about **5–8 GB** for short clips and **8–10 GB** for the 45 s chunked demo (estimate from a 4.0 GB fp16 weight footprint, not a measured Colab number). The 2B model fits a free T4 in float16; 8-bit / 4-bit is not needed. No FlashAttention 2.

## What the notebook demos

- Native `AutoModelForSpeechSeq2Seq` load without `trust_remote_code`.
- A public LibriSpeech clip with WER and wall time.
- Long-form chunking on a 45 s clip (`audio_chunk_index`).
- Word timestamps, verbatim vs clean, and Spanish with auto language detection.

## Links

- Model card: [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- Source post: [x.com/cohere](https://x.com/cohere/status/2129946885452615697)
- License: [Apache 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- Notebook: [`colab/cohere-transcribe-2.0-multilingual-asr.ipynb`](../colab/cohere-transcribe-2.0-multilingual-asr.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/cohere-transcribe-2.0-multilingual-asr.ipynb)
- Related: [Transcribe 2.0 Nano](cohere-transcribe-2.0-nano-multilingual-asr.md), [Granite Speech](granite-speech-5.0-2b-asr-translation.md), [Fluid Speech Pro](Fluid-Speech-Pro-multilingual-asr.md), [Whisper](AIBackends-Whisper-audio-transcription.md)
