# Architecture

`reescale_free` is organized in small layers with one dependency rule:
**code may only depend on layers below it**. The rule is enforced by
`tests/test_architecture.py`, so it cannot erode silently.

```
 cli.py  (composition root: wires adapters into use cases, parses arguments)
    │
    ├── config/     settings files and named profiles
    │
    ├── app/        use cases: doctor, planner, executor, batch
    │      │
    │      ▼
    ├── ports.py    interfaces (Protocols) the app depends on
    │      ▲
    ├── adapters/   implementations that touch the outside world
    │      │
    │      ▼
    └── domain/     pure models and logic (no I/O)
```

| Layer      | May import                  | Must not import                     |
|------------|-----------------------------|-------------------------------------|
| `domain`   | `domain`                    | everything else, `subprocess`, `shutil`, `socket` |
| `ports`    | `domain`                    | everything else, `subprocess`, `shutil`, `socket` |
| `adapters` | `domain`, `ports`           | `app`, `config`, `cli`              |
| `app`      | `domain`, `ports`           | `adapters`, `config`, `cli`, `subprocess`, `shutil`, `socket` |
| `config`   | `domain`                    | everything else                     |
| `cli`      | anything                    | n/a                                 |

The `app` layer never imports an adapter. `cli.py` is the only place that
creates real adapters (for example `SubprocessRunner`) and hands them to the
use cases. Tests hand fakes to the same use cases.

## Layers

### `domain/`

Immutable dataclasses and pure functions.

- `models.py`: `MediaInfo` (including field order, SAR/DAR and streams),
  `StreamInfo`, `JobSettings`, `ScanType`, `CommandResult`.
- `aspect.py` (Phase 3): display-aspect-preserving target dimensions, including
  anamorphic sample aspect ratios.
- `filters.py` (Phase 4): select deinterlacing, inverse-telecine and denoise
  filters from scan type and job settings.
- Phase 6 adds the `Plan` model, chunking, and resume support.

Everything here is unit-testable without FFmpeg, a GPU or a filesystem.

### `ports.py`

Protocols describing what the application needs from the outside:

- `CommandRunner`: the only way external processes are started.
- `ToolLocator`: finds executables (`ffmpeg`, `ffprobe`, `realesrgan-ncnn-vulkan`).
- `MediaInfoReader` and `ScanTypeDetector`: test seams used by the probe use case.
- `EncodeCommandBuilder`: creates commands for frame extraction and final
  encoding, as well as the direct Lanczos encode.
- `UpscaleEngine`: upscales a directory of frames; Real-ESRGAN implements this
  port. Lanczos remains a direct FFmpeg encode path.
- `StateStore`: persists job progress for resume.

Protocols are used only where there are two implementations or a test seam.
Everything else is plain modules and functions.

### `adapters/`

The real implementations: subprocess runner, PATH lookup, ffprobe JSON parser,
FFmpeg `idet` scan detector and command builder, and the Real-ESRGAN wrapper.
Adapters may be tested against the real tools (`integration` and `slow`
markers).

### `app/`

Use cases orchestrating domain logic through ports.

- `doctor` (Phase 1): checks the environment.
- `probe` (Phase 2): combines metadata and scan-type ports into `MediaInfo`.
- `upscale` (Phase 3/4/5): probes a source, selects pre-processing filters,
  then either runs the direct Lanczos encode or extracts, upscales, fits, and
  re-encodes Real-ESRGAN frames. Temporary files are cleaned up on failure.
- Phase 6: the Real-ESRGAN path processes resumable chunks, persists
  `.reescale_state.json`, skips completed chunks, checks estimated disk usage,
  and reports frame progress.
- `batch` (Phase 7): discovers media, processes it sequentially through the
  upscale use cases, isolates per-file failures, skips existing outputs, and
  writes a per-run `batch.log`.
- `quality` (Phase 8): builds side-by-side FFmpeg comparisons and PSNR/SSIM
  metric commands; preview mode adds source-range arguments to Lanczos encode.
- `rife` (Phase 9): adapts RIFE NCNN Vulkan to the frame directory, optional
  temporal TTA, and 2x/3x/4x output frame rate.
- `gui.py` (optional desktop phase): PySide6 composition root for local file
  selection, worker-thread execution, progress/previews, and result download.
- `planner` (later phases): turns `MediaInfo` + `JobSettings` into an
  immutable `Plan`, a list of steps with their exact commands, as data.
- `executor` (Phase 6): runs a `Plan`, handling chunks, resume and progress.
- `batch` (Phase 7): runs many files through the executor.

### `config/` and `cli.py`

`config/` loads `reescale_free.toml` and profiles into `JobSettings`
(Phase 7). `cli.py` stays thin: parse arguments, build adapters, call a use
case, print the result, return an exit code.

## Key design decisions

1. **Plan, then execute.** The planner returns data; the executor runs it.
   `--dry-run` is just "print the plan", and most logic is tested without
   running any command.
2. **Selectable upscale engines.** Lanczos is the no-AI FFmpeg reference;
   Real-ESRGAN is a frame engine behind the `UpscaleEngine` port.
3. **One place starts processes.** All external commands go through
   `CommandRunner` as argument lists, never shell strings. Tests use a fake
   runner that records commands.
4. **Pure domain.** Aspect ratio, filter selection and decisions are plain
   functions with no I/O, so tests are fast and deterministic.
5. **Resumable by design.** The `Plan` models chunks and a settings hash from the
   start, so Phase 6 adds resume without redesign.

## Testing strategy

| Marker        | Needs                    | Runs in CI | Typical target |
|---------------|--------------------------|------------|----------------|
| `unit`        | nothing                  | yes (Linux, Windows) | domain, app with fakes, architecture rules |
| `integration` | FFmpeg                   | yes (Linux)          | adapters against real FFmpeg, synthetic clips |
| `slow`        | GPU + Real-ESRGAN binary | no (local only)      | the AI engine end to end |

## Adding a feature

1. Model the data in `domain/` and write unit tests.
2. If it needs the outside world, add or extend a port in `ports.py`.
3. Implement the port in `adapters/` with integration tests.
4. Write the use case in `app/` against the port; test it with fakes.
5. Wire it in `cli.py`.
