# ACE Music V1 Flash text-to-song

[`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) is ACE Music's **local** text-to-song model (open-sourced 2026-12-11). It writes whole songs — up to **10 minutes** of **48 kHz stereo**, sung in **30 languages** or instrumental — from a text description plus optional lyrics. The language model is [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B-Base) modified into a **looped transformer**; a 2B DiT and a convolutional decoder turn music tokens into audio. The program that runs the weights is [`acemusic`](https://github.com/ACE-Music/ACE-Music-V1-Flash). Public, not gated.

Weights use the [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) (Hub `license: other`), not Apache or MIT. Commercial use is allowed below a **USD 500,000** annual-revenue threshold; offering a self-serve music-generation service needs a separate written license. The [code repository](https://github.com/ACE-Music/ACE-Music-V1-Flash) is Apache 2.0. The LM is derived from Qwen3.5-2B-Base (Apache 2.0).

## Use cases

- **A short local song from a caption and a few lyric lines.** `acemusic run "description" --lyrics-file lyrics.txt -o song.wav`. Optional `--abc` writes melody and chords in ABC notation first. This notebook keeps `--duration` small so a free T4 run can finish.
- **An instrumental bed** (no sung words). Empty lyrics, or lyrics that are only section tags, become `[Instrumental]`. `acemusic examples --language instrumental` lists built-in instrumentals; `acemusic run --example 009 -o duet.flac` is the card's duet example.
- **A CLI-first smoke test of the published installer** on NVIDIA Linux, without the desktop app or the local web page as the main path.

## Not a good fit for

- **A 10-minute song on free Colab.** The model supports up to 600 s. Colab session time and disk (~13 GB of models) make long songs a poor fit; the notebook caps duration.
- **`--lm-backend vllm` on free Colab.** NVIDIA Linux defaults to vLLM, but vLLM's EngineCore plus the PyTorch audio worker exceed Colab's **~12.7 GB host RAM** (hang, then the runtime dies). The only documented T4 float16 run in the backend README was on a machine with **126 GiB** RAM, not 12.7 GB.
- **bfloat16 or FlashAttention-2 on a T4.** T4 is `sm_75`. The Hub `lm/` folder is BF16. `--lm-backend transformers` is a portable baseline that the service guide says runs the **BF16** checkpoint — skip it on a T4.
- **Cloning a real singer's voice or covering a commercial track without rights.** The community license's acceptable-use policy forbids imitating a real, identifiable singer without consent. `--cover` is documented but not used here.
- **Tiny English TTS or voice isolation.** Use [tiny-voca](tiny-voca-4.5M-english-tts.md) / [ZONOS3-Mini](ZONOS3-Mini-voice-clone-tts.md) for speech, or [Inworld Voice Isolator](Inworld-Voice-Isolator-48k.md) to pull a voice out of mixed audio.

## Running it on a free Colab T4

Pick a T4 GPU (*Runtime > Change runtime type > T4 GPU*). Linux x86-64 installer from [INSTALL.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md):

```sh
curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh
```

That installs `acemusic` to `~/.local/bin` (PATH is left alone — add that directory) and runs `acemusic setup`. Disk: **about 13 GB** plus a one-time GGUF convert. Public weights; no Hugging Face token.

This notebook does **not** start vLLM. It uses the documented hybrid from the [C++ backend README](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/backend/README.md#run-the-c-backend): PyTorch for the DiT/decoder, llama.cpp for the language model.

| Switch | Source | Why on a free T4 |
| --- | --- | --- |
| `--backend pytorch --lm-backend cpp --audio-device cuda` | backend README | LM in `acemusic-lm` (GGUF); DiT/decoder stay on released PyTorch CUDA weights |
| `--bits 4` | backend README | default C++ LM file `lm-Q4_K_M.gguf` |
| `--staged` | CLI / INSTALL.md | Unload the LM before audio; one worker at a time |
| `--draft-text 0 --draft-music 0` | CLI / backend README | Do not load a draft GGUF |
| `ACEMUSIC_LOW_VRAM=1` | INSTALL.md (NVIDIA 10 GB) | One audio model on the GPU at a time |
| `ACEMUSIC_DECODER_HALF=1` | service guide / backend README | Float16 decoder; T4 has no native bf16 |
| `ACEMUSIC_PIN_ENCODERS=0` | backend README | Do not page-lock encoder copies |
| `ACEMUSIC_PINNED_RAM_GIB=4` | backend README | Replaces the ~13 GB “enough RAM to pin everything” estimate (Colab is ~12.7 GB) |
| `ACEMUSIC_COMPILE=0` | backend README | Skip TorchInductor warmup (extra RAM and minutes) |

GGUF is **not** on the Hub. The notebook follows the documented convert: llama.cpp `convert_hf_to_gguf.py` (pinned commit in the backend README) on `lm/`, then `src/cpp/convert/convert_lm.py`, then packaged `llama-quantize … Q4_K_M`. Those two scripts are downloaded into `/content/acemusic-convert/src/cpp/convert/` so `convert_dit.py`'s `Path(__file__).parents[3]` import-time path (repo root) exists. `convert_lm.py` only uses `convert_dit.open_safetensors` (no `acemusic` package, no full clone). Prebuilt workers: `acemusic-cpp-linux-x64-cpu` from the same GitHub release (CPU LM so it does not share the T4 with PyTorch).

Expected VRAM is **~8 GB** (INSTALL.md staged 8 GB row: 4.2 GiB, one worker at a time; estimate). `--duration` is seconds, capped at 600; demos use **25 s**.

Full `--backend cpp` (C++ DiT + decoder) needs extra GGUF files and is several times slower than PyTorch on the same card — the README says to choose it only where torch cannot see the GPU.

Do **not** install `flash-attn`. Do **not** replace Colab's torch; `acemusic setup` uses its own uv environment. The local page at `http://127.0.0.1:23765` exists once the service is up — this notebook stays on the CLI.

## What the notebook demos

- Early GPU check (`torch.cuda.is_available()`, device name, free VRAM, host RAM).
- Official `install.sh`, `acemusic hardware`, `acemusic download --precision bf16`.
- Prebuilt C++ workers, GGUF convert to `lm-Q4_K_M.gguf`.
- `acemusic service start --backend pytorch --lm-backend cpp --bits 4 --staged` (live-streamed logs, timeout).
- A short original-lyric song (`--duration 25`), played with `IPython.display.Audio`, with wall time.
- An instrumental prompt (`--duration 25`), same playback and timing.
- `acemusic service stop`, `gc`, and CUDA cache cleanup.

## Links

- Model card: [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
- Code: [ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
- Install guide: [docs/INSTALL.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md)
- CLI reference: [skills/acemusic/references/cli.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/skills/acemusic/references/cli.md)
- Service guide: [skills/acemusic/references/service.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/skills/acemusic/references/service.md)
- C++ backend: [acemusic/backend/README.md](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/backend/README.md#run-the-c-backend)
- Weights license: [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
- Source post: [x.com/acemusicAI](https://x.com/acemusicAI/status/2131437607804391816)
- Notebook: [`colab/ACE-Music-V1-Flash-text-to-song.ipynb`](../colab/ACE-Music-V1-Flash-text-to-song.ipynb)
- [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/donvito/notebooks/blob/main/colab/ACE-Music-V1-Flash-text-to-song.ipynb)
- Related: [tiny-voca 4.5M English TTS](tiny-voca-4.5M-english-tts.md), [ZONOS3-Mini TTS voice clone](ZONOS3-Mini-voice-clone-tts.md), [Inworld Voice Isolator 48 kHz](Inworld-Voice-Isolator-48k.md)
