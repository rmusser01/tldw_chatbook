# Transcription Features

This document describes the transcription capabilities available in tldw_chatbook, including support for multiple providers, languages, and translation features.

## Overview

tldw_chatbook provides a unified transcription service that supports multiple backend providers, each with their own strengths:

- **Faster-Whisper**: Fast, accurate transcription with support for many languages
- **Parakeet ONNX**: Installed, local-only Parakeet v2/v3 INT8 for Library batch
  transcription
- **Qwen2Audio**: Advanced multimodal understanding
- **Parakeet (legacy NeMo)**: NVIDIA's older optimized provider for real-time
  transcription
- **Parakeet-MLX**: The separate Apple Silicon real-time provider
- **Canary**: NVIDIA's multilingual model with translation capabilities

## Installation

### Library Audio and Video

The `audio` and `video` extras each install faster-whisper:

```bash
pip install -e ".[audio]"
pip install -e ".[video]"
```

Add the Parakeet ONNX runtime when you want to select exact
`parakeet-onnx`:

```bash
pip install -e ".[audio,transcription_parakeet_onnx]"
# Or, for video:
pip install -e ".[video,transcription_parakeet_onnx]"
```

### Console Microphone Dictation
```bash
pip install -e ".[speech_recording,transcription_parakeet_onnx]"
```

In the Library audio/video options, select exact `parakeet-onnx`, keep language
`en`, and use **Install verified Parakeet v2 INT8** before using the Console
microphone. The Mic action never downloads a model.

### Legacy NeMo Models (`parakeet` and `canary`)
```bash
pip install -e ".[nemo]"
```

## Configuration

Transcription settings are configured in `~/.config/tldw_cli/config.toml`:

```toml
[transcription]
# Default transcription provider
# Options: "faster-whisper", "qwen2audio", "parakeet", "canary"
default_provider = "faster-whisper"

# Default model for each provider
default_model = "base"

# Language settings
default_language = "en"              # Default language for transcription
default_source_language = ""         # Explicit source language (overrides default_language)
default_target_language = ""         # Target language for translation (if supported)

# Hardware settings
device = "cpu"                       # Options: "cpu", "cuda", "mps" (Apple Silicon)
compute_type = "int8"               # For faster-whisper: "int8", "float16", "float32"

# Advanced settings
use_vad_by_default = false          # Voice Activity Detection
chunk_length_seconds = 40.0         # For Canary long audio processing

# Parakeet-MLX long audio (see "Long Audio Files" below)
parakeet_chunk_duration = 120.0     # Longest chunk, in seconds
parakeet_overlap_duration = 15.0    # How far back from a chunk's end to look for a pause
parakeet_auto_chunk_threshold = 600.0  # Lower it below the chunk duration to split shorter files
```

## Library Batch Routing

For local audio and video ingestion, the Library's **Transcription provider**
menu exposes `default`, `parakeet-mlx`, `parakeet-onnx`, `faster-whisper`, and
`transcribe-cpp`. The visible `default` value is a semantic default: it uses the
configured `[transcription].default_provider` when that is `parakeet-mlx` or
`parakeet-onnx` and the engine can do the work, and faster-whisper otherwise.
For `parakeet-mlx` that also means that its package and model are installed and
the VAD filter is off; an explicit `parakeet-mlx` choice never changes engine.
Translation targets other than `en` fail. `en` remains the default requested
language.

The current Library audio/video form has no translation-target control. The
translation rows below describe stored or programmatic job options, not
controls offered by the form.

| Selected provider | Request | Current batch result |
|---|---|---|
| `default` | Language supported by the configured Parakeet engine | That engine: `parakeet-mlx` or `parakeet-onnx` |
| `default` | `auto`, unsupported language, translation to `en`, or any other configured engine | faster-whisper INT8 |
| `default` | `parakeet-mlx` configured, but not installed or with the VAD filter on | faster-whisper INT8 |
| `default` | Translation to any target other than `en` | Fails; faster-whisper translates only to English |
| `parakeet-mlx` | `en`, or a supported v3 code with a configured v3 model | `[transcription].parakeet_model` |
| `parakeet-mlx` | `auto`, an unsupported language, or any translation | Fails with `Retry with faster-whisper` guidance |
| `parakeet-onnx` | Missing language or `en` | `nemo-parakeet-tdt-0.6b-v2`, INT8 |
| `parakeet-onnx` | Supported non-English code | `nemo-parakeet-tdt-0.6b-v3`, INT8 |
| `parakeet-onnx` | `auto`, an unsupported language, or any translation | Fails with `Retry with faster-whisper` guidance |
| `faster-whisper` | Transcription, or translation with target `en` | faster-whisper INT8 |
| `faster-whisper` | Translation to any target other than `en` | Fails; faster-whisper translates only to English |

The Parakeet model values in this table are selected route/model labels. They
do not attest that a user-selected directory contains that model or verified
model contents.

The exact supported non-English Parakeet v3 codes are `bg`, `hr`, `cs`, `da`,
`nl`, `et`, `fi`, `fr`, `de`, `el`, `hu`, `it`, `lv`, `lt`, `mt`, `pl`, `pt`,
`ro`, `sk`, `sl`, `es`, `sv`, `ru`, and `uk`.

For v3, the requested language selects the route only; it is not passed to the
decoder as a constraint. Results therefore report `requested_language` as the
selected code, `effective_language=auto`, `detected_language=null`, and the
`requested_language_not_enforced` warning. They do not claim that v3 detected
or was forced to the requested language.

Batch transcription never downloads a model in an ingestion worker. Exact
Parakeet uses a user-selected existing local directory and checks that the
required config, vocabulary, encoder, and decoder filenames are present. The
runtime may read at most 64 KiB from a non-symlink receipt; when its repository
and revision metadata identify v2 while v3 is selected, the directory is
rejected. This receipt is not authenticated and does not verify file contents
or v3 eligibility. faster-whisper is also loaded with `local_files_only=True`,
so a missing cache fails clearly instead of starting a worker download.

This Parakeet ONNX batch path is distinct from the legacy NeMo `parakeet`
provider, which the Library does not offer, and the macOS-only `parakeet-mlx`
provider described below. Full
managed v3 artifacts remain deferred.

### Prepare Models Before Starting Ingest

Library ingestion workers are local-only and never download a transcription
model.

- For `parakeet-mlx`, install the model in **Lab > Models** before choosing
  **Start ingest**. Lab offers the English models only; put any other model in
  the Hugging Face cache, or set `parakeet_model` to its local folder.
- When semantic `default` selects faster-whisper, the model picker stays
  disabled, so cache the model configured as `[transcription].default_model`
  (normally `base`, also when that setting names another engine's model) before
  choosing **Start ingest**.
- For exact `faster-whisper`, cache the exact model selected in the Library
  model picker before choosing **Start ingest**.

For example, this prepares semantic `default` when `default_model = "base"`:

```bash
python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"
```

Replace `base` with the configured `default_model` for semantic `default`, or
with the exact model selected for exact `faster-whisper`.

- For exact English Parakeet, select `parakeet-onnx`, keep language `en`, and
  use **Install verified Parakeet v2 INT8**. The installer fills the local
  model folder with the curated v2 installation.
- There is no supported in-app Parakeet v3 acquisition yet. Exact supported
  non-English Parakeet requires a manually obtained existing local directory
  with the required filenames. If you do not already have such a directory,
  select `faster-whisper` for non-English transcription.

Direct or non-batch transcription calls may retain their existing download
behavior. That does not permit a Library ingestion worker to download.

## Available Models

### Parakeet ONNX
- **English model**: `nemo-parakeet-tdt-0.6b-v2` (INT8)
- **Supported non-English model**: `nemo-parakeet-tdt-0.6b-v3` (INT8)
- **Runtime**: `onnx-asr[cpu]==0.12.0`
- **Translation**: Not supported
- **Best for**: Explicit, installed/local Library batch transcription

### Faster-Whisper
- **Models**: tiny, base, small, medium, large-v1, large-v2, large-v3, distil-large-v3
- **Languages**: 100+ languages with automatic detection
- **Translation**: To English only
- **Best for**: General-purpose transcription with good accuracy/speed balance

### Qwen2Audio
- **Models**: Qwen2-Audio-7B-Instruct
- **Languages**: Multiple languages
- **Translation**: Not supported
- **Best for**: Advanced audio understanding and context

### Parakeet (Legacy NeMo Provider)
- **Models**: 
  - nvidia/parakeet-tdt-1.1b (Transducer)
  - nvidia/parakeet-rnnt-1.1b (RNN-Transducer)
  - nvidia/parakeet-ctc-1.1b (CTC)
  - nvidia/parakeet-tdt-0.6b (Smaller variants)
  - nvidia/parakeet-tdt-0.6b-v2 (Latest small model)
- **Languages**: Primarily English
- **Translation**: Not supported
- **Best for**: Real-time transcription, streaming applications

### Canary
- **Models**: 
  - nvidia/canary-1b-flash (Optimized for speed)
  - nvidia/canary-1b (Standard model)
- **Languages**: English, German, Spanish, French
- **Translation**: Between all supported languages
- **Best for**: Multilingual transcription and translation

## Usage in the Application

### Console Dictation

1. Open **Console** and expand the composer.
2. Select **Mic** to record from the default microphone.
3. Select **Rec ●** to stop, or wait for the 60-second limit.
4. After the local **STT…** step, the English transcript is inserted at the
   current caret. It is not sent automatically.

Console dictation uses Parakeet ONNX whenever its runtime, the managed VAD and
a Parakeet model for `transcription.default_language` are installed, and
`transcription.default_provider` is still the shipped `faster-whisper` (or
unset). The model is v2 for English (v3 if only v3 is installed) and v3 for its
validated languages, at `transcription.default_precision` (INT8 by default);
`auto` and other languages stay on faster-whisper. It may be a managed install
from Lab ▸ Models or the Library, a saved external folder,
`transcription.parakeet_onnx_model_dir`, or the verified bundle an older
version installed, which needs no VAD. Any other configured provider is kept.
`dictation.provider` overrides both when it names an installed local engine;
set it to `faster-whisper` to keep Whisper with Parakeet installed. Missing dependencies, model files,
microphone access, empty audio, and transcription failures leave the draft
unchanged and display an error.

### Basic Transcription

1. Navigate to **Library**.
2. Select **Local Audio** or **Local Video**.
3. Choose your transcription settings:
   - **Provider**: Keep the semantic default or select an exact provider.
   - **Model**: Available only when exact `faster-whisper` is selected.
   - **Local Parakeet model folder** and **Install verified Parakeet v2
     INT8**: Available only when exact `parakeet-onnx` is selected.
   - **Language**: `en` by default; use `auto` only with faster-whisper.
4. Select your audio/video files.
5. Choose **Start ingest**.

### Programmatic Translation

The current Library audio/video form does not expose a translation-target
control. Stored or programmatic faster-whisper jobs may request translation
with target `en`; other targets fail. Canary translation remains a legacy
provider capability and is not a current Library workflow.

## Language Codes

Common language codes for transcription:

| Language | Code | Supported By |
|----------|------|--------------|
| English | en | All providers |
| Spanish | es | Faster-Whisper, Canary |
| French | fr | Faster-Whisper, Canary |
| German | de | Faster-Whisper, Canary |
| Chinese | zh | Faster-Whisper, Qwen2Audio |
| Japanese | ja | Faster-Whisper, Qwen2Audio |
| Russian | ru | Faster-Whisper |
| Arabic | ar | Faster-Whisper |
| Hindi | hi | Faster-Whisper |
| Portuguese | pt | Faster-Whisper |

Use "auto" for automatic language detection (Faster-Whisper only).

## Performance Tips

### Model Selection
- **For speed**: Use smaller faster-whisper models or Legacy NeMo `parakeet`
- **For accuracy**: Use larger models (large-v3) or Canary
- **For non-English**: Use Faster-Whisper or Canary

### Hardware Acceleration
- **NVIDIA GPU**: Set `device = "cuda"` for 5-10x speedup
- **Apple Silicon**: Set `device = "mps"` for Metal acceleration
- **CPU**: Use `compute_type = "int8"` for better performance

### Long Audio Files
- **Canary**: Automatically uses chunked processing for files > 40 seconds
- Adjust `chunk_length_seconds` for different chunk sizes
- Smaller chunks (10s) provide better timestamp accuracy
- **Parakeet-MLX**: Splits files longer than `parakeet_chunk_duration` (120
  seconds), or than `parakeet_auto_chunk_threshold` when that is lower. Each
  chunk ends at the quietest 300 ms in its last `parakeet_overlap_duration`
  seconds and the next one starts there, so nothing is transcribed twice.
  Segments keep the model's own sentence times, measured from the start of the
  file.
- `parakeet_overlap_duration` keeps its old name, but chunks no longer overlap:
  it is the pause search window. The default is 15 seconds (it was a 0.5-second
  overlap), and at most half a chunk is searched. Remove or raise an old `0.5`
  in your config: so short a window often holds no pause, and a word can then
  be split between two chunks.

## Advanced Features

### Voice Activity Detection (VAD)
Enable VAD to filter out silence and non-speech segments:
```toml
use_vad_by_default = true
```

### Custom Chunk Sizes
For Canary model, adjust chunk size for long audio:
```toml
chunk_length_seconds = 10.0  # Better for podcasts with timestamps
chunk_length_seconds = 60.0  # Better for long lectures
```

### Batch Processing
The Local Ingestion window supports batch processing:
1. Select multiple audio/video files
2. All files will be processed with the same settings
3. Progress is shown for each file

## Troubleshooting

### Common Issues

**"Model not found"**
- Ensure you've installed the required dependencies
- Follow [Prepare Models Before Starting Ingest](#prepare-models-before-starting-ingest);
  the Library worker will not download a missing model
- For exact Parakeet ONNX, remember that a manual directory is checked only for
  required filenames; the check does not validate their contents
- For semantic `default`, cache `[transcription].default_model` even though the
  model picker is disabled
- For exact `faster-whisper`, cache the exact model selected in the Library
  form before choosing **Start ingest**

**"CUDA out of memory"**
- Use a smaller model
- Reduce batch size to 1
- Set `device = "cpu"` as fallback

**"NeMo toolkit not installed"**
- Install with: `pip install -e ".[nemo]"`
- Requires Python 3.8+ and compatible PyTorch

**Poor transcription quality**
- Try a larger model
- Ensure audio quality is good (clear speech, minimal background noise)
- Specify the correct source language instead of using "auto"

### Language Detection Issues
- Faster-Whisper's "auto" detection works best with >30 seconds of audio
- For short clips, manually specify the language
- Canary requires explicit language specification

## API Integration

For programmatic access, use the TLDW API integration:
1. Configure TLDW API settings in Tools & Settings
2. Use the API ingestion windows for remote processing
3. Supports the same transcription options as local processing
