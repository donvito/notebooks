# ACE Music V1 Flash text-to-song

[`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) is ACE Music's **local** text-to-song model (open-sourced 2026-12-11). It writes whole songs — up to **10 minutes** of **48 kHz stereo**, sung in **30 languages** or instrumental — from a text description plus optional lyrics. The language model is [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) modified into a **looped transformer**; a 2B DiT and a convolutional decoder turn music tokens into audio. The program that runs the weights is [`acemusic`](https://github.com/ACE-Music/ACE-Music-V1-Flash). Public, not gated.

Weights use the [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) (Hub `license: other`), not Apache or MIT. Commercial use is allowed below a **USD 500,000** annual-revenue threshold; offering a self-serve music-generation service needs a separate written license. The [code repository](https://github.com/ACE-Music/ACE-Music-V1-Flash) is Apache 2.0. The LM is derived from Qwen3.5-2B-Base (Apache 2.0).

## Use cases

- **A short local song from a caption and a few lyric lines.** `acemusic run "description" --lyrics-file lyrics.txt -o song.wav`. Optional `--abc` writes melody and chords in ABC notation first. This notebook keeps `--duration` small so a free T4 run can finish.
- **An instrumental bed** (no sung words). Empty lyrics, or lyrics that are only section tags, become `[Instrumental]`. `acemusic examples --language instrumental` lists built-in instrumentals; `acemusic run --example 009 -o duet.flac` is the card's duet example.
- **A CLI-first smoke test of the published installer** on NVIDIA Linux, without the desktop app or the local web page as the main path.

## Not a good fit for

- **A 10-minute song on free Colab.** The model supports up to 600 s. Colab session time and disk (~13 GB of models) make long songs a poor fit; the notebook caps duration.
- **bfloat16 or FlashAttention-2 on a T4.** T4 is `sm_75`. The Hub `lm/` folder is BF16. This notebook uses the documented **INT8** language model (`lm-int8/`, for vLLM on 10–20 GB GPUs) plus `ACEMUSIC_DECODER_HALF` (float16 decoder).
- **The Transformers LM backend on this GPU.** `--lm-backend transformers` is a portable baseline that the service guide says runs the **BF16** checkpoint. Do not use it on a T4.
- **Cloning a real singer's voice or covering a commercial track without rights.** The community license's acceptable-use policy forbids imitating a real, identifiable singer without consent. `--cover` is documented but not used here.
- **Tiny English TTS or voice isolation.** Use [tiny-voca](tiny-voca-4.5M-english-tts.md) / [ZONOS3-Mini](ZONOS3-Mini-voice-clone-tts.md) for speech, or [Inworld Voice Isolator](Inworld-Voice-Isolator-48k.md) to pull a voice out of mixed audio.

## Running it on a free Colab T4

Pick a T4 GPU (*Runtime > Change runtime type > T4 GPU*). Linux x86-64 installer from [INSTALL.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md):

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh
```

That installs `acemusic` to `~/.local/bin` (PATH is left alone — add that directory), runs `acemusic setup`, and downloads the models this GPU needs. Disk: **about 13 GB**. Public weights; no Hugging Face token.

NVIDIA Linux defaults to **vLLM** for the language model and **PyTorch** for the DiT and decoder. A T4 has about **15 GB** of VRAM and **no native bfloat16**. This notebook does **not** follow `torch_dtype="auto"` / BF16. It uses the documented low-VRAM / staged path:

| Switch | Source | Why on a T4 |
| --- | --- | --- |
| `--precision int8` | CLI / service guide | `lm-int8/` is the vLLM checkpoint for 10–20 GB GPUs |
| `--staged` | CLI / INSTALL.md | Unload the LM before audio; one worker at a time (INSTALL.md: 8 GB GPU) |
| `ACEMUSIC_LOW_VRAM=1` | INSTALL.md (NVIDIA 10 GB) | Low-VRAM NVIDIA path with an INT8 LM |
| `ACEMUSIC_DECODER_HALF=1` | service guide (12 GB row: float16 decoder) | T4 has no native bf16 |
| `--backend pytorch --lm-backend vllm --audio-device cuda` | INSTALL.md / CLI | NVIDIA Linux default, CUDA audio |

Expected VRAM is **~8 GB** (INSTALL.md staged 8 GB row: 4.2 GiB, one worker at a time; estimate, not a measured Colab number). `--duration` is seconds, capped at 600; demos use **25 s**.

If vLLM / PyTorch will not start, INSTALL.md's fallback for other GPUs or CPU is **`--backend cpp`** after the matching [C++ programs](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/backend/README.md#run-the-c-backend) and GGUF weights are installed. Do not invent other flags.

Do **not** install `flash-attn`. Do **not** replace Colab's torch; `acemusic setup` uses its own uv environment. The local page at `http://127.0.0.1:23765` exists once the service is up — this notebook stays on the CLI.

## What the notebook demos

- Early GPU check (`torch.cuda.is_available()`, device name, free VRAM).
- Official `install.sh`, `acemusic hardware`, `acemusic download --precision int8`.
- `acemusic service start` with INT8 + staged + low-VRAM / float16-decoder env.
- A short original-lyric song (`--duration 25`), played with `IPython.display.Audio`, with wall time.
- An instrumental prompt (`--duration 25`), same playback and timing.
- `acemusic service stop`, `gc`, and CUDA cache cleanup.

## Links

- Model card: [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
- Code: [ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
- Install guide: [docs/INSTALL.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md)
- CLI reference: [skills/acemusic/references/cli.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/skills/acemusic/references/cli.md)
- Service guide: [skills/acemusic/references/service.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/skills/acemusic/references/service.md)
- Weights license: [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
- Source post: [x.com/acemusicAI](https://x.com/acemusicAI/status/2131437607804391816)
- Notebook: [`colab/ACE-Music-V1-Flash-text-to-song.ipynb`](../colab/ACE-Music-V1-Flash-text-to-song.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/ACE-Music-V1-Flash-text-to-song.ipynb)
- Related: [tiny-voca 4.5M English TTS](tiny-voca-4.5M-english-tts.md), [ZONOS3-Mini TTS voice clone](ZONOS3-Mini-voice-clone-tts.md), [Inworld Voice Isolator 48 kHz](Inworld-Voice-Isolator-48k.md)
