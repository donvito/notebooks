# Cohere Transcribe 2.0 Nano multilingual ASR

[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) is Cohere and Cohere Labs’ 450M FastConformer encoder-decoder ASR (Apache 2.0, Hub **456.0M** parameters). It is the smaller sibling of Transcribe 2.0 and keeps the same 14 languages, language detection, verbatim/clean modes, and word timestamps. Weights are public (not gated). Native `transformers` on git main (`cohere_asr_v2`); no `trust_remote_code`. Audio is resampled to 16 kHz.

## Use cases

- **A small Apache-2.0 multilingual ASR** when 450M is enough and the 2B download is not.
- **Captions, dictation, and on-device-style transcription** with word timestamps and a clean/verbatim switch.
- **CPU or a free T4**, because the 912 MB checkpoint is small enough for Colab CPU on short clips.

## Not a good fit for

- **Best English / far-field accuracy.** The 2B card leads the Open ASR and Far-field leaderboards; use [`cohere-transcribe-2.0-multilingual-asr.ipynb`](../colab/cohere-transcribe-2.0-multilingual-asr.ipynb).
- **Streaming, diarization, or speech translation.** Pair diarization with [`Nemotron-3-Diarization.ipynb`](../colab/Nemotron-3-Diarization.ipynb).
- **Languages outside** ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh.
- **The Hugging Face ASR pipeline.** It does not build this model’s decoder prompt; use `apply_transcription_request`.

## Running it on a free Colab T4

Pick a T4 GPU (CPU works for short clips). Install transformers from git main (PyPI 5.26.0 does not include `cohere_asr_v2` yet). Do not reinstall Colab’s CUDA torch. Checkpoint dtype is bfloat16 (`model.safetensors` 912 MB); this notebook loads **float16** + SDPA on GPU. Expected VRAM is about **1.5–3 GB** (estimate from a 0.91 GB fp16 weight footprint, not a measured Colab number). **CPU-friendly:** float32 weights are about 1.8 GB of RAM. No FlashAttention 2.

## What the notebook demos

- Native `AutoModelForSpeechSeq2Seq` load without `trust_remote_code`.
- A public LibriSpeech clip with WER and wall time.
- Long-form chunking on a 45 s clip (`audio_chunk_index`).
- Word timestamps, verbatim vs clean, and Spanish with auto language detection.
- A CPU fallback note when CUDA is missing.

## Links

- Model card: [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
- Source post: [x.com/cohere](https://x.com/cohere/status/2129946885452615697)
- License: [Apache 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
- Notebook: [`colab/cohere-transcribe-2.0-nano-multilingual-asr.ipynb`](../colab/cohere-transcribe-2.0-nano-multilingual-asr.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/cohere-transcribe-2.0-nano-multilingual-asr.ipynb)
- Related: [Transcribe 2.0](cohere-transcribe-2.0-multilingual-asr.md), [Granite Speech](granite-speech-5.0-2b-asr-translation.md), [Fluid Speech Pro](Fluid-Speech-Pro-multilingual-asr.md), [Whisper](AIBackends-Whisper-audio-transcription.md)
