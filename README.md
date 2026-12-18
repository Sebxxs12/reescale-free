# reescale_free

Free, open-source video upscaler focused on **anime**. It takes low-resolution
sources (typically 480p DVD/web rips) and produces clean 1080p output using a
fully scriptable pipeline built on **FFmpeg** and **Real-ESRGAN**
(`realesr-animevideov3`), with zero licensing costs and no cloud dependency.

> Status: early development. See [PLAN.md](PLAN.md) for the phased roadmap.

## Goals

- **Free**: only open-source tools, no paid services, no API keys.
- **Good results for anime**: line-art-aware AI upscaling with proper
  pre-processing (deinterlacing / inverse telecine, optional denoise).
- **Cross-vendor GPU support**: uses `realesrgan-ncnn-vulkan`, which runs on
  NVIDIA, AMD and Intel GPUs through Vulkan (no CUDA or PyTorch required).
- **Safe and resumable**: long jobs can be interrupted and resumed without
  starting over.
- **Simple to use**: one command for one file, one command for a whole folder.

## Non-goals

- Training or fine-tuning models.
- Distributing or hosting upscaled copyrighted content.
- Real-time playback upscaling (use [Anime4K](https://github.com/bloc97/Anime4K)
  with mpv for that).

## How it works

```
 input (480p)
     |
     v
 [1] Probe          ffprobe: resolution, fps, scan type, audio/subtitle tracks
     |
     v
 [2] Pre-process    deinterlace (bwdif) or IVTC (fieldmatch + decimate),
     |              optional light denoise
     v
 [3] Upscale        Real-ESRGAN (ncnn-vulkan), 2x/3x/4x model pass
     |
     v
 [4] Fit            Lanczos resize to exact target (e.g. 1920x1080)
     |
     v
 [5] Encode         x265/x264 10-bit, CRF 18-22; audio and subtitles copied
     |
     v
 output (1080p)
```

Upscale factor from 480p to 1080p is 2.25x. The model is run at 2x (or 4x) and
the result is fitted to the exact target size with Lanczos.

## Why pre-processing matters

Most 480p anime comes from DVDs and often has interlacing combing or telecine
duplicate frames. AI upscalers amplify these defects instead of hiding them, so
`reescale_free` detects and fixes them **before** upscaling. Encoding in 10-bit
(`yuv420p10le`) avoids banding in the flat colors and gradients typical of anime.

## Requirements

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) and `ffprobe` available in `PATH`
- [`realesrgan-ncnn-vulkan`](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan)
  binary (with the model files for the selected `--model`; default:
  `realesr-animevideov3`)
- A Vulkan-capable GPU (recommended). CPU-only works but is very slow.

## Installation

```bash
git clone https://github.com/Sebxxs12/reescale-free.git
cd reescale-free
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick start

```bash
reescale-free doctor                      # FFmpeg, ffprobe and Real-ESRGAN found?
reescale-free upscale episode01.mp4 -o episode01_1080p.mkv
```

The defaults are `--engine auto --scale auto --target 1080`. With
`realesrgan-ncnn-vulkan` installed (on `PATH`, via `--realesrgan-path` or the
`REESCALE_REALESRGAN` environment variable) the first lines read, for a 360p source:

```text
Engine: auto -> Real-ESRGAN (C:\tools\realesrgan\realesrgan-ncnn-vulkan.exe)
Scale: auto -> 3x (640x360 source, 1080p target)
```

If the binary is not found, the job still runs but prints a `WARNING` and uses
Lanczos, which only resizes and adds **no** detail. Fix that before judging quality.

## Usage

```bash
# Check that external tools are available
reescale-free doctor

# Inspect a file's metadata and detected scan type
reescale-free probe episode01.mkv
reescale-free probe episode01.mkv --json

# Upscale a single file to 1080p with the Lanczos reference
reescale-free upscale episode01.mkv -o episode01_1080p.mkv --engine lanczos

# Upscale frame-by-frame with Real-ESRGAN
reescale-free upscale episode01.mkv -o episode01_1080p.mkv --engine realesrgan --model realesr-animevideov3 --scale 2 --gpu 0

# Preview the commands without running them
reescale-free upscale episode01.mkv -o episode01_1080p.mkv --engine lanczos --dry-run

# Process the Real-ESRGAN job in resumable chunks
reescale-free upscale episode01.mkv -o episode01_1080p.mkv --engine realesrgan --chunk-size 1000

# Continue an interrupted matching job
reescale-free upscale episode01.mkv -o episode01_1080p.mkv --engine realesrgan --chunk-size 1000 --resume

# Upscale a whole folder
reescale-free batch ./episodes --out ./episodes_1080p --target 1080

# Use a named profile or a TOML config
reescale-free batch ./episodes --out ./episodes_1080p --profile dvd-anime
reescale-free batch ./episodes --out ./episodes_1080p --config reescale_free.toml --profile quality

# Create a side-by-side comparison and optional PSNR/SSIM metric
reescale-free compare episode01_lanczos.mkv episode01_ai.mkv -o comparison.mkv --timestamp 30 --duration 5 --metric ssim

# Upscale only a 5-second preview with Lanczos
reescale-free upscale episode01.mkv -o preview.mkv --engine lanczos --preview-start 30 --preview-seconds 5

# Interpolate Real-ESRGAN frames 2x with RIFE
reescale-free upscale episode01.mkv -o episode01_48fps.mkv --engine realesrgan --interpolation rife --interpolation-scale 2 --rife-model rife-v4

# Enable RIFE temporal TTA for stronger temporal consistency
reescale-free upscale episode01.mkv -o episode01_48fps.mkv --engine realesrgan --interpolation rife --temporal-tta
```

## Desktop GUI

Install the optional desktop dependencies and open the window:

```powershell
pip install -e ".[gui]"
reescale-free gui
```

The GUI supports file selection/drop, Lanczos/Real-ESRGAN settings, live frame
progress and previews, RIFE interpolation settings, and buttons to open the
result or its containing folder.

Build a Windows executable locally:

```powershell
pip install -e ".[gui,packaging]"
pyinstaller reescale_free.spec
.\dist\reescale-free.exe
```

The executable is a PySide6 launcher. FFmpeg/ffprobe must be installed; on
Windows, the app also detects the standard Gyan FFmpeg WinGet installation when
it is not on `PATH`. Other FFmpeg installations and optional Real-ESRGAN or RIFE
binaries must be available on `PATH` or configured through their environment
variables.

`doctor`, `probe`, and both `upscale` engines are implemented. The default engine
is `auto` (Real-ESRGAN when installed); `--engine lanczos` is the no-AI reference. Real-ESRGAN runs through
`realesrgan-ncnn-vulkan`; provide its location with `--realesrgan-path` or the
`REESCALE_REALESRGAN` environment variable. Its options include `--model`,
`--scale 2|3|4`, `--gpu`, `--tile-size`, and `--frame-format png|jpg`.
Supported model names are `realesr-animevideov3`, `realesrgan-x4plus`,
`realesrgan-x4plus-anime`, and `realesrnet-x4plus`. The AI path extracts frames
to a temporary directory, upscales and fits them with Lanczos, then encodes
them with audio, subtitles, and metadata from the source; temporary frames are
removed after success and retained as resumable state after an interrupted AI job. `--dry-run` prints all three commands without
executing them. `--force` is required to replace an existing output.
`--deinterlace auto|off|force` and `--denoise` apply to either engine.
Real-ESRGAN jobs use 1000-frame chunks by default. Each chunk is tracked in
`.reescale_state.json` beside the output. `--resume` skips completed chunks,
but refuses to continue if input, output, settings, frame count, or chunk size
changed. Temporary chunk frames are removed after a successful encode.
Batch processing is sequential and continues after a corrupt or failed file. It
skips existing outputs by default; use `--force` to replace them. `--pattern`
can be repeated to limit the input glob. A batch run writes `batch.log` and
returns a non-zero exit code when at least one file fails.

Named profiles are `dvd-anime`, `web-anime`, `fast`, and `quality`. You can
also create `reescale_free.toml`:

```toml
[defaults]
engine = "lanczos"
target_height = 1080
codec = "libx265"
crf = 20
deinterlace = "auto"
denoise = false

[profiles.quality]
engine = "realesrgan"
target_height = 1080
model = "realesr-animevideov3"
scale = 4
codec = "libx265"
crf = 18
denoise = true
```

Precedence is `CLI > selected profile > [defaults] > built-in defaults`.

### RIFE frame interpolation

Use `--interpolation rife` with `--engine realesrgan` to double, triple, or
quadruple the temporal frame count (`--interpolation-scale 2|3|4`). RIFE runs
after Real-ESRGAN and before the final Lanczos fit. The output frame rate is
multiplied by the selected scale. `--temporal-tta` enables RIFE temporal TTA,
which can improve consistency at extra processing cost.

Install `rife-ncnn-vulkan` and select the model with `--rife-model`. You can
provide the executable with `--rife-path` or `REESCALE_RIFE`. Supported model
choices are `rife-v4`, `rife-v4.6`, and `rife-v4.25`.

## Project layout

```
reescale-free/
├── src/reescale_free/
│   ├── cli.py             # thin CLI and composition root (wires adapters into use cases)
│   ├── domain/            # pure models, aspect math, and logic; no I/O
│   ├── ports.py           # interfaces (Protocols) the app depends on
│   ├── adapters/          # ffmpeg/ffprobe, Real-ESRGAN, subprocess, state file
│   ├── app/               # use cases: doctor, probe, upscale, planner, executor, batch
│   └── config/            # settings files and profiles
├── tests/                 # pytest suite (includes architecture rules)
├── docs/ARCHITECTURE.md   # layers, dependency rules, design decisions
├── PLAN.md                # phased development plan
└── README.md
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the dependency rules between
layers; they are enforced by the test suite.

## Development

Create a local virtual environment and install the development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

The `.venv/` directory is ignored by Git. On Windows, install FFmpeg separately
so both `ffmpeg` and `ffprobe` are available in `PATH`:

```powershell
winget install --id Gyan.FFmpeg --exact
```

Then run the tests using the virtual environment. Unit tests need no external
tools; integration tests use FFmpeg. Slow GPU tests are opt-in:

```bash
.\.venv\Scripts\python.exe -m pytest -m "unit or integration"
.\.venv\Scripts\python.exe -m pytest -m slow
```

Each phase in [PLAN.md](PLAN.md) has explicit acceptance tests. A phase is
finished only when its tests pass.

## Performance notes

- GPU is the bottleneck. A 24-minute episode can take from a few minutes to a
  couple of hours depending on GPU and model.
- Phase 5 uses temporary frame files and cleans them when each job finishes;
  chunking and resume support are planned for Phase 6.
- Free Google Colab GPUs are fine for testing but not for long production runs.

## What to expect

Upscaling a heavily compressed web rip (for example, 640x360 H.264 at ~139 kb/s)
will **not** look like a native 1080p Blu-ray release. Knowing what AI models
can and cannot do helps you judge results honestly (use `reescale-free lab` for
a synchronized, zoomed A/B crop):

- **What AI improves:**
  - Sharper, cleaner line art with less stair-stepping/aliasing than Lanczos.
  - Smoother flat-colour fills and cleaner edges around characters.
  - Fewer visible compression blocks when paired with `--denoise medium` (or `--denoise auto` / `--profile web-anime-compressed`) and `--deband`.
- **What AI cannot recover:**
  - Fine background texture or small facial detail already destroyed by low-bitrate compression.
  - Severe macroblocking, banding, or mosquito noise if fed directly to the model without pre-filtering (Real-ESRGAN can sharpen those artifacts).
  - Temporal flicker on fast pans (models run frame-by-frame).

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for hardware benchmark methodology and RTX 4060 Laptop measurements (placeholders until measured on real hardware).

## Limitations

- AI upscaling predicts detail; it does not recover real information. Results
  look cleaner, but very aggressive settings can look over-smoothed.
- Temporal consistency is limited since the chosen model works frame by frame.
- Quality depends heavily on the source (heavy compression artifacts reduce it).

## Troubleshooting

- **`ffmpeg` or `ffprobe` was not found:** install FFmpeg and restart the terminal
  so `PATH` includes both executables. Check with `ffmpeg -version` and
  `ffprobe -version`.
- **Real-ESRGAN was not found:** pass `--realesrgan-path /full/path/to/realesrgan-ncnn-vulkan`
  or set `REESCALE_REALESRGAN`.
- **Vulkan initialization fails:** verify the GPU driver and Vulkan runtime,
  try another `--gpu` id, or use `--engine lanczos`.
- **An output already exists:** add `--force` to replace it.
- **Resume refuses a job:** do not change input, output, engine, model, scale,
  codec, CRF, filters, tile, GPU, frame format, or chunk size after starting.
- **A batch reports failures:** inspect `batch.log` beside the batch output
  directory; the run continues and exits non-zero when any file fails.

## Licenses and legal

- This project: MIT (see [LICENSE](LICENSE)).
- Real-ESRGAN: BSD-3-Clause. FFmpeg: LGPL/GPL depending on build.
- This project calls external binaries and does not copy code from AGPL
  projects such as Video2X.
- Use it on content you own or have permission to process. Distributing
  upscaled copyrighted material may infringe copyright.

## Contributing

Issues and pull requests are welcome once Phase 1 is complete. Please include
tests for any new behavior.
