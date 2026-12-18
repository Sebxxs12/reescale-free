# Benchmarks

> [!NOTE]
> Numbers below are **placeholders** until measured on the reference hardware with
> `realesrgan-ncnn-vulkan` installed. Do not treat `TBD` entries as measured results.

## Reference machine

- **OS:** Windows 11
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **CPU:** AMD Ryzen 7 7435HS
- **RAM:** 16 GB
- **Reference clip:** MP4 H.264, 640x360, 30 fps, ~139 kb/s video (10 s slice)

## How to measure

1. Verify the AI path is green:
   ```powershell
   reescale-free doctor
   ```
2. Run a 10 s AI preview and watch **Task Manager → Performance → GPU** for peak VRAM:
   ```powershell
   reescale-free upscale sample.mp4 -o bench_10s.mkv --preview-start 10 --preview-seconds 10 --denoise medium --deband
   ```
3. Generate a synchronized A/B crop sheet:
   ```powershell
   reescale-free lab sample.mp4 --at 13.0 --crop 160x90+240+100 --variants lanczos,animevideov3,x4plus-anime --denoise medium --deband
   ```

## Results (640x360 → 1080p, 10 s / 300 frames)

| Variant | Model / Scale | Pre-filter | Avg FPS | Total time (10 s clip) | Peak VRAM | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `lanczos` | FFmpeg Lanczos | `off` | `TBD` | `TBD` | N/A | Baseline resize (no AI) |
| `animevideov3` | `realesr-animevideov3` (3x) | `off` | `TBD` | `TBD` | `TBD` | Default fast AI path |
| `animevideov3` | `realesr-animevideov3` (3x) | `medium` + `deband` | `TBD` | `TBD` | `TBD` | Recommended for < 400 kb/s sources |
| `x4plus-anime` | `realesrgan-x4plus-anime` (4x) | `medium` + `deband` | `TBD` | `TBD` | `TBD` | Sharper, slower |
