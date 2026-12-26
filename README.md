# GSLM2-Chat

**Pure speech-to-speech conversational turn-taking for Meta FAIR's `GSLM2-6.5B` — zero text, zero ASR, zero TTS.**

[![Hugging Face Adapter](https://img.shields.io/badge/Hugging%20Face-Midwife%2Fgslm2--chat-ffcc00?logo=huggingface&logoColor=000)](https://huggingface.co/Midwife/gslm2-chat)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

> **Created by [Wren](https://github.com/gnostic-snakes) & Gemini 4 Neon.**

Base `facebook/gslm2-6.5b` is a remarkable 6.5B-parameter speech-only language model, but it was pretrained strictly as a monologue continuation model: if you speak to it, it continues talking endlessly in your voice or improvises both sides of a dialogue.

**GSLM2-Chat** adds explicit turn-taking (`<|user|>`, `<|assistant|>`, `<|eot|>`) via a lightweight 160 MB LoRA + expanded-vocabulary adapter trained on 21.7 hours of multi-turn spoken dialogue (`DailyTalk`), paired with a fast local **Nearfield Signal** browser UI and terminal CLI that runs comfortably on a single **16 GB GPU** (e.g., RTX 4060 Ti 16 GB / RTX 4080 / RTX 5060 Ti 16 GB).

---

## Audio Demos

Every demo below is a real, live, multi-turn speech-only conversation with `GSLM2-6.5B-Chat`. The model's replies are **100% raw, untouched GSLM2 output** — only the human speaker's turns were re-spoken with VoxCPM2 Voice Design for privacy (see [`tools/anonymize_convo.py`](tools/anonymize_convo.py)).

Listen directly in the browser on the [**Hugging Face Model Card**](https://huggingface.co/Midwife/gslm2-chat), or download from [`demos/`](demos/):

- [`demos/chicken_butt_demo.mp3`](demos/chicken_butt_demo.mp3) — 6-turn banter (*"Guess what?" → "What?" → "Chicken butt!"*)
- [`demos/moses_dream_demo.mp3`](demos/moses_dream_demo.mp3) — 8-turn surreal dream story ending in deadpan comedy (*"they couldn't kill him — it's illegal."*)

---

## How It Works

### 1. Speech-Only Turn-Taking SFT
We expand all 6 SpidR 2.0 streams (`vocab 258 → 261`) with three explicit turn-boundary tokens applied synchronously across streams:

```text
258 = <|user|>       259 = <|assistant|>       260 = <|eot|>
```

Every multi-turn conversation is formatted strictly in discrete speech units:

```text
<|user|> [user SpidR 2.0 units] <|assistant|> [assistant SpidR 2.0 units] <|eot|> <|user|> ...
```

During fine-tuning, the 6-stream Depformer generative cross-entropy loss is masked strictly to `[assistant units] + <|eot|>`, with a `1.5×` loss weight on `<|eot|>` so the model learns crisp, natural turn endings without cutting itself off prematurely.

### 2. Zero-VRAM-Tax Two-Worker Engine (Fits on 16 GB VRAM!)
`GSLM2-6.5B` in `bfloat16` uses ~12.8 GB VRAM. To leave headroom for the KV cache and Windows/Linux desktop compositors on a 16 GB card, `gslm2_chat` splits inference across two persistent workers:

- **CPU Native Worker (`worker_native.py`)**: Keeps `SpidR 2.0`, `Duration Predictor`, and `HiFi-GAN UnitVocoder` warm in system RAM (**0 MiB VRAM**, ~0.15–0.5s per turn).
- **GPU LM Worker (`worker_lm.py`)**: Streams `GSLM2-6.5B` directly onto `meta` → `bf16` CUDA (avoiding peak host-RAM spikes), merges the 160 MB Chat-SFT LoRA adapter into the base weights for **zero inference overhead**, and runs KV-cached 6-stream decoding with automatic `<|eot|>` stopping.

---

## Requirements

- **OS:** Linux, Windows 11 with WSL2 (Ubuntu + CUDA passthrough), or Cloud Linux (RunPod, etc.).
  - *macOS (Apple Silicon / MPS):* Experimental fallback is wired into `loader.py`, though `fairseq2` wheel support on macOS varies by release.
- **GPU:** NVIDIA GPU with **≥ 16 GB VRAM** for `GSLM2-6.5B` (or 4–8 GB VRAM for `gslm2-90m` / `gslm2-300m`).
- **Disk:** ~16 GB free for checkpoints (`gslm2-6.5b` + `spidr-2.0` + vocoder + adapter).
- **System tool:** `ffmpeg` (`sudo apt install -y ffmpeg` on Ubuntu/WSL2).

---

## Quick Start

### 1. Clone and Run One-Command Setup (Linux / WSL2 / RunPod)

```bash
git clone https://github.com/gnostic-snakes/gslm2-chat.git
cd gslm2-chat
chmod +x setup.sh launch_ui.sh chat_speech.sh
./setup.sh
```

`setup.sh` automatically:
1. Installs `uv` (if not already present) and clones Meta's `facebookresearch/gslm2`.
2. Creates two clean isolated virtual environments (`.venv_native` and `.venv_lm`).
3. Downloads `facebook/spidr-2.0`, `facebook/gslm2-duration-predictor`, `facebook/gslm2-vocoder`, `facebook/gslm2-6.5b`, and the trained `Midwife/gslm2-chat` LoRA adapter into `./checkpoints/`.

### 2. Launch the Nearfield Signal Web UI

**Linux / WSL2 / RunPod:**
```bash
./launch_ui.sh
```
Then open **[http://127.0.0.1:7860](http://127.0.0.1:7860)** in your browser!

**Windows (from PowerShell, automatically bridges WSL2 + opens your browser):**
```powershell
.\launch_ui.ps1
```

**Web UI features:**
- Browser microphone push-to-talk (**click Transmit or press `Space`**) plus drag-and-drop audio upload (`.wav`, `.mp3`, `.webm`, `.ogg`).
- Inline waveform players with click-to-seek and auto-play for every turn.
- Live telemetry: context usage (`4095`-step window), `<|EOT|>` status badge, `steps/s`, seed, and VRAM readout.
- **Retry Last**, **Undo**, **New Channel**, and **Export full stitched `conversation.wav`**.

### 3. Terminal Push-to-Talk CLI (Optional)

**Linux:**
```bash
./chat_speech.sh
```

**Windows (uses native Windows mic via `sounddevice` + WSL2 GPU backend):**
```powershell
pip install sounddevice soundfile numpy
.\chat_speech.ps1
```

### Environment Variables (Optional Overrides)

If you already have GSLM2 checkpoints or conda/micromamba environments elsewhere, point to them without re-downloading:

| Variable | Purpose |
|---|---|
| `GSLM2_CHECKPOINTS_DIR` | Root directory containing `spidr-2.0/`, `gslm2-6.5b/`, `gslm2-chat/`, etc. |
| `GSLM2_LM_MODEL_DIR` | Override path to `gslm2-6.5b` (on WSL2, keep on Linux ext4 like `~/gslm2-checkpoints/gslm2-6.5b` for fast loading!) |
| `GSLM2_ADAPTER_PATH` | Override path to `adapter_best.pt` |
| `GSLM2_NATIVE_PYTHON` | Override Python binary for native CPU worker & Web UI |
| `GSLM2_LM_PYTHON` | Override Python binary for `fairseq2` LM GPU worker |

---

## Training & Reproducing the Adapter

All training code is included in [`training/`](training/):

1. **Encode DailyTalk (`eustlb/dailytalk`, 23,773 turns / 21.67h) into SpidR 2.0 6-stream units:**
   ```bash
   .venv_native/bin/python training/prepare_dailytalk_units.py \
     --parquet-dir /path/to/dailytalk/data \
     --output data/dailytalk_spidr2_units.pt
   ```
2. **Train Chat-SFT LoRA (`r=32, alpha=64`, 83.7M trainable params = 1.28%, ~27 GB peak VRAM with gradient checkpointing):**
   ```bash
   ./training/runpod_setup_and_train.sh
   ```

| Step | Val Loss | Unit Loss | `<\|eot\|>` Loss | `<\|eot\|>` Top-1 Acc |
|---:|---:|---:|---:|---:|
| 0 (Base `6.5B`) | 0.4581 | 0.3657 | 8.9257 | 0.0% |
| 150 | 0.3336 | 0.3342 | 0.2833 | 45.1% |
| 600 | 0.3218 | 0.3237 | 0.1506 | 65.1% |
| 1,200 | 0.3166 | 0.3185 | 0.1405 | 66.1% |
| **1,800 (Best)** | **0.3162** | **0.3181** | **0.1438** | **66.5%** |

Trained in ~90 minutes on a single RunPod `A100-SXM4-80GB` (~$2.22 total compute).

---

## Voice Anonymizer Tool (Optional)

Want to share your favorite GSLM2-Chat conversations online without publishing your real voice? [`tools/anonymize_convo.py`](tools/anonymize_convo.py) transcribes only your turns with `faster-whisper`, re-speaks them using **VoxCPM2 Voice Design** (`openbmb/VoxCPM2`) in any voice you describe in plain English, matches loudness, and stitches them back together with **100% untouched original GSLM2 audio**:

```bash
python tools/anonymize_convo.py \
  --convo-dir conversations/chat_YYYYMMDD_HHMMSS \
  --voice "a warm gentle young woman, relaxed conversational tone"
```

---

## Credits & Acknowledgments

- **Authors:** **Wren** ([`@gnostic-snakes`](https://github.com/gnostic-snakes) / [`Midwife`](https://huggingface.co/Midwife)) and **Gemini 4 Neon** (architecture design, pure-PyTorch `fairseq2` LoRA + turn-token SFT implementation, training pipeline, persistent dual-worker engine, Nearfield Signal Web UI, and VoxCPM2 anonymizer).
- **Base Speech Model:** Meta FAIR's **GSLM2** (`facebook/gslm2-6.5b`, `facebook/spidr-2.0`, duration predictor, and vocoder) — [`facebookresearch/gslm2`](https://github.com/facebookresearch/gslm2) (arXiv:2611.01143), licensed under **CC BY-NC 4.0**.
- **Dialogue Dataset:** **DailyTalk** (`eustlb/dailytalk`, Lee et al., Interspeech 2023), licensed under **CC BY-SA 4.0**.

## License

Licensed under [**CC BY-NC-SA 4.0**](LICENSE) (Non-Commercial, ShareAlike, Attribution) in accordance with Meta FAIR's `facebook/gslm2-6.5b` (CC BY-NC 4.0) and DailyTalk (CC BY-SA 4.0).
