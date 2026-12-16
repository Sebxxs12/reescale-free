# Development Plan: reescale_free

Incremental plan. Every phase ends with a working, testable result and
explicit acceptance tests. Do not start a phase until the previous one passes.

Test markers: `unit` (pure Python, fast), `integration` (needs FFmpeg),
`slow` (needs GPU / Real-ESRGAN binary). CI runs `unit` and `integration`;
`slow` runs locally.

---

## Phase 0: Project foundation

**Goal:** installable package, CLI skeleton, test tooling.

**Deliverables**
- `pyproject.toml` (src layout, `reescale-free` entry point, dev extras)
- `src/reescale_free/` with `__init__.py` (version) and `cli.py`
- `pytest` configured with markers
- `.gitignore`, `LICENSE` (decide MIT)

**Acceptance tests**
- `pip install -e ".[dev]"` succeeds
- `reescale-free --version` prints the version
- `reescale-free --help` lists the planned subcommands
- Unknown subcommand exits non-zero

---

## Phase 0.5: Architecture skeleton

**Goal:** fix the project structure before features pile up. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Deliverables**
- Layer packages: `domain/`, `adapters/`, `app/`, `config/`, plus `ports.py`
- Base immutable models (`MediaInfo`, `JobSettings`, `ScanType`, `CommandResult`)
- Ports: `CommandRunner`, `ToolLocator`, `UpscaleEngine`, `StateStore`
- `docs/ARCHITECTURE.md`, README layout updated

**Acceptance tests**
- Architecture test enforces the dependency rules between layers
- The rule checker itself is tested against deliberately bad imports

---

## Phase 1: Environment check (`doctor`)

**Goal:** detect external dependencies and fail early with clear messages.

**Deliverables**
- `adapters/runner.py` (`SubprocessRunner`) and `adapters/tools.py`
  (PATH lookup, explicit path, env var `REESCALE_REALESRGAN`)
- `domain/tooling.py`: FFmpeg version parser and the list of required and
  optional encoders/filters (`libx265`, `bwdif`, `fieldmatch`, `decimate`, ...)
- `app/doctor.py`: use case returning a report; `reescale-free doctor` prints
  a pass/fail table (`--realesrgan-path` to point at the binary)

**Acceptance tests**
- unit: tool lookup with a fake PATH (found / missing)
- unit: version parser on sample outputs
- unit: doctor with a fake runner (all ok, missing tool, missing encoder/filter)
- integration: `doctor` reports ffmpeg correctly on a real install
- Missing required tool gives exit code 1 and an install hint

---

## Phase 2: Probe

**Goal:** understand the input before touching it.

**Deliverables**
- `adapters/ffprobe.py`: run `ffprobe -print_format json` and parse a typed
  `MediaInfo` (width, height, fps, duration, codec, pix_fmt, audio/subtitle
  streams, `field_order`, SAR/DAR)
- `adapters/idet.py`: infer progressive / interlaced / telecined scan type
  from FFmpeg `idet` counts and stream field-order metadata on a bounded sample
- `app/probe.py`: coordinate metadata reading and scan detection through ports
- `reescale-free probe FILE [--json]`

**Acceptance tests**
- unit: JSON parsing from stored ffprobe fixtures (progressive, interlaced,
  multi-audio, no audio, odd SAR)
- integration: generate tiny synthetic clips with FFmpeg (`testsrc`) and verify
  resolution/fps/duration are read correctly
- integration: synthetic interlaced clip is flagged as interlaced

---

## Phase 3: Baseline pipeline (FFmpeg only, no AI)

**Goal:** end-to-end encode with Lanczos scaling. Becomes the quality
reference and the fallback path.

**Deliverables**
- `domain/aspect.py`: calculate an even target width from display aspect ratio,
  including anamorphic DVD sources (SAR != 1)
- `adapters/ffmpeg.py`: build the FFmpeg command (Lanczos scale, square-pixel
  output, 10-bit x265/x264, CRF, copy audio/subtitles, preserve metadata)
- `app/upscale.py`: validate output safety, build the command, and execute it
  through the `CommandRunner` port
- `reescale-free upscale FILE -o OUT --engine lanczos`
- `--dry-run` prints the exact FFmpeg command; `--force` explicitly replaces
  an existing output

**Acceptance tests**
- unit: command builder and aspect calculation for 4:3, 16:9, anamorphic
  720x480, odd dimensions
- integration: synthetic 480p clip -> 1080p output, verify with ffprobe
  (resolution, pix_fmt, duration within 0.1 s, audio stream preserved)
- integration: subtitles and multiple audio tracks survive muxing
- unit: output never overwrites input; existing output requires `--force`

---

## Phase 4: Pre-processing

**Goal:** remove interlacing and telecine so the AI does not amplify them.

**Deliverables**
- `domain/filters.py`: choose filter chains from scan type and job settings
  - progressive: no deinterlace filters
  - interlaced: `bwdif` (default)
  - telecined: `fieldmatch,decimate` (23.976 fps result)
  - optional light denoise (`hqdn3d`, off by default)
- Apply the selected chain before Lanczos scaling in `adapters/ffmpeg.py`
- `--deinterlace auto|off|force` uses Phase 2 detection; `--denoise` opts into
  the light denoise filter

**Acceptance tests**
- unit: filter chain selection for every scan type and flag combination
- integration: synthetic interlaced clip -> output flagged progressive
- integration: synthetic 3:2 pulldown clip -> output at 23.976 fps with no
  duplicate-frame pattern
- Regression: progressive input is bit-for-bit unaffected by the pre-process stage

---

## Phase 5: AI upscaling engine

**Goal:** frame-by-frame Real-ESRGAN upscale.

**Deliverables**
- `adapters/realesrgan.py`: wrapper over `realesrgan-ncnn-vulkan`
  (`-n MODEL -s 2|3|4 -f png|jpg -g GPU -t TILE`)
- `app/upscale.py`: extract pre-processed frames into a temporary directory,
  upscale them, verify output names/count, fit with Lanczos to the exact target,
  then encode and mux audio, subtitles, and metadata from the source
- Always clean temporary frames on success and failure
- `--engine realesrgan|lanczos`, `--model`, `--scale`, `--gpu`, `--tile-size`,
  and `--frame-format`
- Keep the output frame rate consistent with deinterlacing/IVTC (`bwdif`
  doubles it; `fieldmatch,decimate` reduces 29.97 fps to 23.976 fps)

**Acceptance tests**
- unit: Real-ESRGAN command builder, scale/model and GPU/tile validation
- integration: synthetic frame sequence is extracted, fitted, and muxed with
  audio/subtitles and metadata; frame count and duration are preserved
- slow: 10-frame clip upscaled; output frame count equals input frame count
- slow: PSNR/SSIM of AI output vs. Lanczos baseline computed and logged
  (sanity check only; sharper edges expected, no strict threshold)
- Failure handling: binary crash, missing model, or frame mismatch returns a
  clear error and cleans up temp files

---

## Phase 6: Robustness, resume and streaming

**Goal:** long episodes must survive interruption and not eat the disk.

**Deliverables**
- Chunked processing (1000 frames by default) with a state file
  (`.reescale_state.json`): completed chunks, settings hash
- `--resume` continues from the last completed chunk; refuses if settings changed
- Persistent temp frame storage for resume, cleanup after success, disk-space
  pre-check, estimate of required space
- Progress reporting (frames done, fps, ETA)
- Graceful Ctrl+C

**Acceptance tests**
- unit: state file read/write, settings-hash mismatch detection
- integration: kill the process mid-run, resume, final output identical to an
  uninterrupted run (frame count and duration)
- Disk-space check blocks a run when the free space is below the estimate

---

## Phase 7: Batch mode and configuration

**Goal:** process whole seasons with one command.

**Deliverables**
- `reescale-free batch DIR --out DIR` with repeatable glob filters, skip-existing,
  sequential queue, per-file `batch.log`, and final summary
- Config file (`reescale_free.toml`): defaults and named profiles
  (`dvd-anime`, `web-anime`, `fast`, `quality`)
- Precedence: CLI overrides > selected profile > config defaults > built-in defaults
- Per-file failure does not stop the queue; non-zero exit if any failed

**Acceptance tests**
- unit: config loading, profile override precedence (CLI > profile > defaults)
- integration: folder with 3 synthetic clips, one corrupt -> 2 succeed,
  1 reported failed, correct exit code
- Re-running skips finished files

---

## Phase 8: Quality tooling and packaging

**Goal:** make results comparable and the project releasable.

**Deliverables**
- `reescale-free compare A B -o OUT` (side-by-side sample export with optional
  PSNR/SSIM metrics)
- `upscale --preview-start N --preview-seconds N` (Lanczos preview from a timestamp)
- Usage guide, troubleshooting, sample commands, and architecture docs
- CI (lint, type check, unit + integration, package build), release workflow
  to PyPI, tagged `v0.1.0`
- Optional: Windows/Linux binaries bundle instructions

**Acceptance tests**
- integration: preview of 5 seconds produces a 5 s clip
- CI green on Linux and Windows
- Fresh-clone install and run follows README with no manual fixes

---

## Phase 9 (optional, later)

- RIFE NCNN frame interpolation, 2x/3x/4x, optional temporal TTA
- Temporal-consistency improvements remain optional follow-up work

---

## Phase 10: desktop GUI and Windows executable

- PySide6 desktop window for source selection and output download
- Drag-and-drop input, engine/settings controls, progress and live previews
- Open result or output folder after completion
- PyInstaller Windows executable spec
- GitHub Actions artifact workflow for `desktop-v*` tags
- External FFmpeg/ffprobe, Real-ESRGAN and RIFE tools remain separate runtime dependencies

---

## Working agreements

- One branch per phase (`phase-N-name`), merged to `main` when its tests pass.
- Test fixtures are generated with FFmpeg `lavfi` sources; no copyrighted media
  is stored in the repo.
- Type hints everywhere; `ruff` + `mypy --strict` run in CI on every PR.
- Respect the layer dependency rules in `docs/ARCHITECTURE.md` (checked by tests).
- Every external command is built as a list (never a shell string) and is
  unit-testable without running it.

## Risks

| Risk | Mitigation |
|---|---|
| No GPU on the dev machine | Lanczos engine as fallback; `slow` tests are opt-in |
| Wrong aspect ratio on DVD sources | Dedicated SAR/DAR tests in Phase 3 |
| Disk usage from temp frames | Chunking and space checks in Phase 6 |
| Model/binary version drift | Version checks in `doctor`, pin tested versions in docs |
| License contamination | Only call external binaries; do not copy AGPL code |
