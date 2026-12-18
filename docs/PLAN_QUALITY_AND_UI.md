# Plan: visible quality + a modern GUI (agent brief)

This file is written for a coding agent (Antigravity / Opus, Copilot or a human).
Read it fully, then execute **one task per pull request**, in order.

## 0. Ground rules (non-negotiable)

1. **Architecture is enforced by tests** (`tests/test_architecture.py`).
   `domain` -> domain; `ports` -> domain; `adapters` -> domain, ports; `app` -> domain, ports;
   `config` -> domain; `cli.py` is the composition root. `domain`, `ports`, `app` and `config`
   must not import `subprocess`, `shutil` or `socket`. Anything that touches the OS goes in `adapters/`.
2. **External commands are argument lists, never shell strings.**
3. **Every task ships with tests.** Before opening a PR run:
   `ruff check . && ruff format --check . && mypy && pytest -m "not slow"`.
   GUI tests need PySide6: `pip install -e ".[gui]"` and `QT_QPA_PLATFORM=offscreen pytest tests/test_gui.py`.
4. **Commits are authored by the repository owner** (`Sebxxs12`). Do not add `Co-Authored-By`,
   `Claude-Session` or "Generated with ..." lines to commits or PR bodies.
5. **Say what was verified and what was not.** Tests marked `slow` need a GPU and the
   `realesrgan-ncnn-vulkan` binary; they have never been run in CI. Do not claim AI output
   quality you have not seen. Attach before/after crops to the PR when you have them.
6. Never commit third-party model weights, binaries or copyrighted artwork. Downloaded files are untrusted.
7. Small PRs, conventional titles, English docs/code; user-facing chat is in Spanish.

## 1. Where we are

- Full pipeline exists: probe -> preprocess -> frames in chunks -> Real-ESRGAN -> Lanczos fit -> x265/x264 10-bit, with resume.
- **Root cause of "no improvement":** the default engine was Lanczos (a plain resize). Branch
  `auto-engine-default` (PR pending) makes `--engine auto --scale auto` the default: AI if the
  binary is found, otherwise Lanczos **with a loud warning**. Merge it first (task Q1).
- Reference user setup: Windows 11, RTX 4060 Laptop (8 GB VRAM), Ryzen 7 7435HS, 16 GB RAM.
  Reference source: MP4 H.264, 640x360, 30 fps, ~139 kb/s video. That is a very compressed web rip,
  so blocking/mosquito noise is the main enemy, not just low resolution.

## 2. Part A: make the AI run and make the gain obvious

### Q1. Merge the auto-engine PR
Review CI, merge `auto-engine-default`. Update README "Quick start" so the first command uses defaults.
**Done when:** `reescale-free upscale in.mp4` on a machine with the binary prints
`Engine: auto -> Real-ESRGAN` and `Scale: auto -> 3x` for a 360p source.

### Q2. `doctor` must prove the AI path works
Today `doctor` only checks that the binary exists. Add:
- model files present next to the binary (`models/realesr-animevideov3-x2|x3|x4.param/.bin`, and any model the chosen profile needs);
- a **GPU smoke test** (new port method or `adapters/` check): upscale a generated 64x64 PNG with `-n realesr-animevideov3 -s 2`, expect a 128x128 output; report device and time;
- clear remediation text (where to download, where to unzip, env var `REESCALE_REALESRGAN`).
- Windows: also look in `%LOCALAPPDATA%/reescale-free/realesrgan/` and next to the executable.
**Tests:** unit tests with fake runner/locator; the smoke test is `slow`.

### Q3. Guided install of the engine (optional, opt-in)
`reescale-free install-engine` downloads the official Real-ESRGAN ncnn-vulkan release for the OS,
verifies a pinned SHA-256, unzips into the user data dir. Show URL and size first and ask confirmation.
Pin versions in `config/engines.py`. Never disable TLS verification. If the download fails, print manual steps.
**Tests:** hash mismatch is rejected; zip-slip paths rejected; network is injected (port), never real in tests.

### Q4. A synchronized, zoomed A/B "lab" (the missing proof)
The user compared unsynchronized frames in VLC. Build a tool that removes that excuse:
- `reescale-free lab in.mp4 --at 13.0 --crop 160x90+240+100 --variants lanczos,animevideov3,x4plus-anime`
- extracts the **same timestamp** from the source and each variant, crops the same region,
  enlarges with **nearest-neighbour** (so pixels are honest), writes `lab/` PNGs plus one
  `comparison.png` (labelled columns) and an HTML page with a split slider.
- Variants run on a **short clip (3-5 s)**, not the whole file.
- Allow AI in `preview` (today preview supports Lanczos only): render N seconds with the chosen engine.
**Done when:** one command produces a comparison image the user can read in a minute.

### Q5. Pre-filter for heavily compressed sources (biggest likely win at 139 kb/s)
Real-ESRGAN sharpens blocking and ringing. Add an optional `denoise` stage **before** extraction:
- levels `off|light|medium|strong` mapped to FFmpeg filter chains (`hqdn3d`, `nlmeans`, `deblock`; `bm3d` only if present, detect via `-filters`);
- new profile `web-anime-compressed` (default for sources < 400 kb/s or height <= 480) and a heuristic in `auto` that picks it, logged to the user;
- optional light **deband** after the model (`gradfun`/`deband`) before the 10-bit encode.
**Tests:** command-builder unit tests; integration test that the filter chain runs in FFmpeg.
**Report in the PR:** Q4 comparison for off vs light vs medium on a real clip.

### Q6. Model choices and tuning
- Add engines/models via the existing `UpscaleEngine` port, without breaking `auto`:
  `realesr-animevideov3` (default, fast), `realesrgan-x4plus-anime` (sharper, slower, x4 only),
  and, if its licence allows bundling instructions, **Real-CUGAN** ncnn-vulkan (denoise levels -1/0/1/2/3)
  as an alternative engine. Keep each behind a clear name.
- Tile size: default `-t 0` (auto). On 8 GB VRAM expose `--tile` and retry with a smaller tile on out-of-memory (detect from stderr).
- GPU selection: `--gpu-id`, and prefer the discrete GPU on laptops (list devices in `doctor`).
- `auto` model choice: animevideov3 for speed; recommend x4plus-anime only in `lab` unless the user asks.

### Q7. Speed: do not upscale the same frame twice
Anime has many duplicated frames. Detect them (`mpdecimate` or a hash of the extracted frame), upscale unique frames only,
and re-time on encode. Must keep audio sync and stay resumable. Measure fps before/after on the reference machine.

### Q8. Colour correctness
Untagged SD video is usually BT.601; encoding as BT.709 shifts colours. Read the source colour tags,
default untagged <= 576p to BT.601 -> BT.709 conversion (`scale=...:in_color_matrix=bt601:out_color_matrix=bt709`),
tag the output (`-colorspace bt709 -color_primaries bt709 -color_trc bt709`), expose `--color-matrix auto|bt601|bt709`.
**Tests:** command assertions plus an integration test reading tags back with ffprobe.

### Q9. Expectation management and benchmark doc
README section "What to expect": a 360p/139 kb/s source will not look native 1080p; list what AI improves
(line clarity, flat colours) and what it cannot (lost texture, heavy blocking). Add `docs/BENCHMARK.md` with
fps/VRAM on the RTX 4060 once measured (leave placeholders and say so until real numbers exist).

## 3. Part B: modern, minimalist GUI with anime touches

Current GUI: PySide6, one 528-line `gui.py` with inline QSS. Goal: split it, theme it, make it feel like a product.

### U1. Structure first (no visual change)
Turn `gui.py` into a package `src/reescale_free/gui/`:
`app.py` (entry), `theme.py` (design tokens + QSS generator), `widgets/` (reusable), `views/` (screens),
`worker.py` (QThread worker, already exists as `UpscaleWorker`), `i18n.py`.
Keep `reescale-free-gui` working and all current GUI tests green. The GUI may import `app`/`domain` and adapters through the composition root only.

### U2. Design tokens and themes
`theme.py` defines tokens (colour, spacing 4/8/12/16/24, radius 10/14, type scale) and generates the QSS from them.
- Dark default + light; follow OS setting; one accent.
- Palette idea: near-black ink background (#0F1115), raised surface (#171A21), hairline borders,
  text (#E8EAF0 / #9AA3B2), **sakura accent** (#FF7AA2) with a secondary **sky** (#6EC1FF) for progress/info.
- Bundle **Inter** and **Noto Sans JP** (both SIL OFL; include licence files) from `assets/fonts/`.
- Icons: a single open-licence set (e.g. Lucide, ISC) as SVG in `assets/icons/`, tinted by theme.
**Accessibility:** contrast >= 4.5:1 for text, visible focus rings, full keyboard navigation.

### U3. Layout (minimal, one flow)
Single window, three zones, no tabs maze:
1. **Drop zone** (centre when empty): "Drop an episode here" with browse button; shows file card after load
   (thumbnail, resolution, fps, bitrate, a verdict chip like "Compressed web rip, 360p").
2. **Preset row** instead of many dropdowns: `Clean anime` / `Compressed source` / `DVD` / `Fast`
   (maps to profiles; `Compressed source` enables Q5). Target resolution as a segmented control (720 / 1080 / 1440 / 4K).
3. **Advanced drawer** (collapsed): engine, model, scale, denoise, codec, CRF, interpolation, tile, GPU.
Bottom bar: engine status badge (green "AI ready - RTX 4060", amber "Using basic resize: AI engine not found" with a Fix button
that runs `doctor`/`install-engine`), primary **Upscale** button, ETA.

### U4. Before/after viewer (the feature that sells it)
`Preview frame` button: take frame at the playhead, run source vs result through the engine on one frame (seconds, not minutes),
and show a **split slider** with zoom/pan (mouse wheel, nearest-neighbour above 200%), synced crop. This reuses the Q4 logic via the app layer.

### U5. Queue and progress
Queue panel (batch): per-item state, reorder, remove, pause/resume (uses existing resume state).
Progress: stage names (Analyse / Extract / Upscale / Encode), frames done, fps, ETA, cancel that leaves a resumable state.
Toasts for completion; "Open folder" action (Windows: guarded `os.startfile`, already in `_open_path`).

### U6. Anime touches (tasteful, original, never copyrighted)
- Subtle **screentone/halftone** dot pattern in empty states and card corners (SVG, low opacity, themed).
- **Sakura accent** gradient on the primary button hover and progress bar; petal burst animation (<= 600 ms) on completion, honouring "reduce motion".
- **Speed-line** progress variant: thin diagonal lines moving behind the bar while processing.
- Status labels with kana as secondary text: 待機中 (idle), 処理中 (processing), 完了 (done), エラー (error), always paired with English/Spanish.
- Speech-bubble style toasts with a small tail.
- An **original** mascot (simple geometric fox/cat spirit drawn by us, SVG) for empty/error states. **Do not** use or imitate existing characters, logos or studio art.
- Window title bar and icon: a minimalist "upscale arrows" glyph with a petal.

### U7. i18n and polish
Spanish + English (`i18n.py`, no extra deps: dict catalogues or Qt `.ts` files), language switch in settings, persisted via `QSettings`.
Remember window size, last folder, last preset. Drag-and-drop of multiple files fills the queue.

### U8. Packaging
Verify the `desktop.yml` build ships fonts/icons (PyInstaller datas), the app icon, and runs without a console on Windows.
Add a screenshot of each theme to the README.

## 4. Suggested order and what to ask the owner

Order: Q1, Q2, Q4 (proof), Q5 (likely biggest gain), U1, U2, U3, U4, Q3, Q6, Q7, Q8, U5, U6, U7, Q9, U8.

Ask the owner to run, on the RTX 4060 machine, and paste the output:
1. `reescale-free doctor`
2. `reescale-free lab sample.mp4 --at 13 ...` (after Q4) and send the `comparison.png`
3. fps and VRAM during a 10 s AI clip (Task Manager > GPU)

## 5. Definition of done for the project goal

On the reference 360p clip, the `comparison.png` (same frame, same crop) shows the AI result clearly cleaner on
line art than Lanczos, with compression blocks not amplified; `doctor` is green; the GUI starts with the engine badge green and
Upscale works with no command-line knowledge.
