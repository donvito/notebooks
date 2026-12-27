# LongCat-AudioDiT2-NAR-3.5B voice-cloning TTS

[`meituan-longcat/LongCat-AudioDiT2-NAR-3.5B`](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B) is Meituan's 3.5B non-autoregressive LongCat-AudioDiT2 text-to-speech model (MIT). It synthesizes English and Chinese speech and can clone a voice from a reference clip plus its transcript. Output is mono 24 kHz. The Hub repo sets `library_name` to transformers. A 2.5B autoregressive sibling is at [`meituan-longcat/LongCat-AudioDiT2-AR-2.5B`](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B).

The card ships two full checkpoints. `dmdr/` is the distilled two-step schedule. `nft/` is reward-fine-tuned and uses 16 denoising steps with APG. Each subfolder's safetensors total about 15.3 GB on disk (float32). Inference is the GitHub package [`meituan-longcat/LongCat-AudioDiT2`](https://github.com/meituan-longcat/LongCat-AudioDiT2): `LongCatAudioDiT.from_pretrained` then `model.synthesize`. Bundled UMT5 components are Apache 2.0.

## Use cases

- **English or Chinese product voice with zero-shot cloning.** Condition on a short reference wav and a matching transcript. The notebook clones the bundled Hub clip `assets/prompt.wav` using the transcript from the card and GitHub README.
- **A faster 2-step distilled checkpoint on a free T4.** `dmdr` is the default here. The card's Seed-ZH RTFx figure for this distilled NAR model was measured on an H800, not on Colab.
- **A permissive MIT path** with Hugging Face-compatible weights. LoRA post-training code lives in the same GitHub repo; this notebook does not train.

## Not a good fit for

- **Cloning a real person without consent.** The notebook and card are for synthesis you are allowed to run. The default demos use the authors' bundled prompt clip.
- **Tiny English-only on-device TTS.** See [`phonon-31m-en-streaming-tts.ipynb`](../colab/phonon-31m-en-streaming-tts.ipynb) or [`Silencio-2-tts-voice-clone.ipynb`](../colab/Silencio-2-tts-voice-clone.ipynb).
- **The AR 2.5B sibling, or running `nft` and `dmdr` together.** The AR checkpoint is a different Hub repo. `nft` is another ~15.3 GB download and 16 steps; the notebook does not load it by default.
- **Colab-free huge multi-speaker drama.** Drama 3 needs a Pro A100.

## Running it on a free Colab T4

Pick a T4 GPU. Official CLI loading is float32 weights plus `model.vae.to_half()` on CUDA. A ~15.3 GB float32 checkpoint does not fit in Colab's ~12.7 GB host RAM, so this notebook downloads only `dmdr/`, loads float16 with `low_cpu_mem_usage` and `device_map={"": "cuda"}`, keeps the UMT5 text encoder in float32, and generates under CUDA autocast float16. The T4 has no native bfloat16. First run downloads about 15.3 GB of `dmdr` shards plus the tokenizer and `assets/prompt.wav`. Pin `transformers>=4.52.3,<5` as in the package. Do not replace Colab's torch.

Measured on a real Tesla T4 after load: **7.69 GB** allocated, **7.93 GB** peak, 5.8 GB free. English clone of the bundled prompt succeeded (`longcat-en-clone.wav`, 3.33 s @ 24 kHz). The Chinese clone hit `NanError: NaN in attention output` in `CrossAttnProcessor` (pinned `e806e733`, `modules.py:620-622`). Wrapping only `scaled_dot_product_attention` was not enough: `to_q`/`to_k`/`to_v` still run in float16, overflow to Inf, and `RMSNorm(Inf)` is NaN before SDPA. Autocast around `synthesize` also recasts the fp32 UMT5 encoder. The notebook keeps `encode_text` in float32, runs Cross/self-attention in float32, and computes fp16 Linear/Conv1d/GRN in float32 (weights stay float16). Extra VRAM is activations only, not the 15 GB weights.

## What the notebook demos

- Early GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- GitHub install of `longcat-audiodit`, keeping Colab's torch.
- Runtime check and T4 float16.
- Download of `dmdr` only, plus the bundled prompt wav.
- Load with the Python API, `vae.to_half()`, fp32 text encoder, and a T4 stability patch (UMT5 out of autocast; DiT Linear/Conv/GRN/attention in fp32).
- English clone of `assets/prompt.wav` using the README transcript and the README English line.
- Chinese clone of the same voice using the README Chinese line.
- Optional upload of your own reference clip and transcript.
- An optional markdown note on switching to `nft` (not run).
- Caveats and cleanup, with peak VRAM.

## Links

- Model card: [meituan-longcat/LongCat-AudioDiT2-NAR-3.5B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B)
- Sibling: [meituan-longcat/LongCat-AudioDiT2-AR-2.5B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B)
- Source post: [x.com/aitrackerbot](https://x.com/aitrackerbot/status/2130862402442830285)
- Code: [meituan-longcat/LongCat-AudioDiT2](https://github.com/meituan-longcat/LongCat-AudioDiT2)
- Notebook: [`colab/LongCat-AudioDiT2-NAR-3.5B-voice-cloning-tts.ipynb`](../colab/LongCat-AudioDiT2-NAR-3.5B-voice-cloning-tts.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/LongCat-AudioDiT2-NAR-3.5B-voice-cloning-tts.ipynb)
- Related: [ZONOS3-Mini](ZONOS3-Mini-voice-clone-tts.md), [Audio8](Audio8-TTS-Realistic-Air-voice-clone.md), [Ming-3.0-tts 0.5B](Ming-3.0-tts-0.5B.md), [Silencio-2](Silencio-2-tts-voice-clone.md), [Phonon 31M](phonon-31m-en-streaming-tts.md)
