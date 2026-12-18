# Benchmarks

Measured on the reference hardware with `realesrgan-ncnn-vulkan-20220424-windows`
and FFmpeg 9.1.

## Reference machine

- **OS:** Windows 11
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **CPU:** AMD Ryzen 7 7435HS
- **RAM:** 16 GB
- **Measured clip:** `onepiece_demo.mp4` (H.264, 640×480, 23.98 fps, 2.5 s / 59 frames) with `denoise=medium`, `deband=on`, `libx265` CRF 19.

## Measured results (640×480 anime → 1080p / 1440p)

| Model | Target | Temp format | Tile | Measured time (59 f) | End-to-end FPS | Est. 24 min (34,560 f) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `realesr-animevideov3` (3×) | 1080p | `png` | `0` (auto) | 9.2 s | 6.4 fps | ~90 min | PNG disk I/O bottleneck |
| **`realesr-animevideov3` (3×)** | **1080p** | **`jpg`** | **`0` (auto)** | **5.5 s** | **10.7 fps** | **~54 min** | **Recommended (+67% faster than PNG)** |
| `realesr-animevideov3` (3×) | 1080p | `jpg` | `256` | 5.5 s | 10.7 fps | ~54 min | Same speed as `tile=0` on 8 GB VRAM |
| **`realesr-animevideov3` (3×)** | **1440p (2K)** | **`jpg`** | **`0` (auto)** | **6.7 s** | **8.8 fps** | **~66 min** | **Best 2K speed/quality ratio** |
| `realesrgan-x4plus-anime` (4×) | 1440p (2K) | `jpg` | `0` (auto) | 34.5 s | 1.7 fps | ~5.6 h | 5.2× slower; best for stills or short clips |

> [!TIP]
> **Optimal GUI Advanced settings for RTX 4060 (8 GB VRAM):**
> `model = realesr-animevideov3`, `scale = auto`, `temp format = jpg`, `tile = 0`, `chunk = 250`, `dedup = on` (skips byte-identical frames in anime for additional speedup).
