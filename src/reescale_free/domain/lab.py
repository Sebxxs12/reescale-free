"""Pure domain logic for the synchronized A/B comparison lab."""

from __future__ import annotations

import html
import re
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

from .models import SCALE_AUTO

_CROP_RE = re.compile(r"^(\d+)x(\d+)\+(\d+)\+(\d+)$")

# Alias -> (engine, model, default_scale)
VARIANT_PRESETS: dict[str, tuple[str, str, int]] = {
    "lanczos": ("lanczos", "", SCALE_AUTO),
    "animevideov3": ("realesrgan", "realesr-animevideov3", SCALE_AUTO),
    "realesr-animevideov3": ("realesrgan", "realesr-animevideov3", SCALE_AUTO),
    "x4plus-anime": ("realesrgan", "realesrgan-x4plus-anime", 4),
    "realesrgan-x4plus-anime": ("realesrgan", "realesrgan-x4plus-anime", 4),
    "x4plus": ("realesrgan", "realesrgan-x4plus", 4),
    "realesrgan-x4plus": ("realesrgan", "realesrgan-x4plus", 4),
}


@dataclass(frozen=True)
class CropRegion:
    """Pixel crop box in WxH+X+Y coordinates."""

    width: int
    height: int
    x: int
    y: int

    def as_ffmpeg_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"


@dataclass(frozen=True)
class LabVariant:
    """One upscaling variant to render and compare in the lab."""

    name: str
    engine: str
    model: str
    scale: int


def parse_crop(spec: str) -> CropRegion:
    """Parse ``WxH+X+Y`` (for example ``160x90+240+100``)."""
    match = _CROP_RE.match(spec.strip())
    if match is None:
        raise ValueError(f"invalid crop {spec!r}; expected WxH+X+Y (e.g. 160x90+240+100)")
    width, height, x, y = (int(group) for group in match.groups())
    if width < 2 or height < 2:
        raise ValueError("crop width and height must be at least 2 pixels")
    return CropRegion(width=width, height=height, x=x, y=y)


def default_crop(src_width: int, src_height: int) -> CropRegion:
    """Choose a centered 25% crop (at least 64x36, clamped to source bounds)."""
    if src_width < 2 or src_height < 2:
        raise ValueError("source dimensions must be at least 2x2")
    width = min(src_width, max(64, (src_width // 4) & ~1))
    height = min(src_height, max(36, (src_height // 4) & ~1))
    x = max(0, (src_width - width) // 2)
    y = max(0, (src_height - height) // 2)
    return CropRegion(width=width, height=height, x=x, y=y)


def validate_crop(crop: CropRegion, src_width: int, src_height: int) -> CropRegion:
    """Ensure ``crop`` fits completely inside ``src_width`` x ``src_height``."""
    if crop.x < 0 or crop.y < 0:
        raise ValueError("crop offsets must be zero or greater")
    if crop.x + crop.width > src_width or crop.y + crop.height > src_height:
        raise ValueError(
            f"crop {crop.width}x{crop.height}+{crop.x}+{crop.y} exceeds "
            f"source dimensions {src_width}x{src_height}"
        )
    return crop


def scale_crop(
    crop: CropRegion,
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> CropRegion:
    """Map a source-space crop onto an upscaled output of ``dst_width`` x ``dst_height``."""
    scale_x = dst_width / src_width
    scale_y = dst_height / src_height
    x = max(0, min(dst_width - 2, round(crop.x * scale_x)))
    y = max(0, min(dst_height - 2, round(crop.y * scale_y)))
    width = max(2, min(dst_width - x, round(crop.width * scale_x)))
    height = max(2, min(dst_height - y, round(crop.height * scale_y)))
    return CropRegion(width=width, height=height, x=x, y=y)


def parse_variants(spec: str) -> tuple[LabVariant, ...]:
    """Parse a comma-separated list of variant names, preserving order without duplicates."""
    tokens = [part.strip().lower() for part in spec.split(",") if part.strip()]
    if not tokens:
        raise ValueError("at least one variant must be specified")
    variants: list[LabVariant] = []
    seen: set[str] = set()
    for token in tokens:
        preset = VARIANT_PRESETS.get(token)
        if preset is None:
            valid = ", ".join(sorted(VARIANT_PRESETS))
            raise ValueError(f"unknown variant {token!r}; choose from: {valid}")
        if token in seen:
            continue
        seen.add(token)
        engine, model, scale = preset
        variants.append(LabVariant(name=token, engine=engine, model=model, scale=scale))
    return tuple(variants)


def clip_window(at: float, clip_seconds: float, duration_s: float) -> tuple[float, float, float]:
    """Compute ``(clip_start, clip_duration, offset_in_clip)`` centered around ``at``."""
    if at < 0:
        raise ValueError("--at timestamp must be zero or greater")
    if clip_seconds <= 0:
        raise ValueError("--clip-seconds must be greater than zero")
    if duration_s <= 0:
        raise ValueError("input duration must be positive")
    clamped_at = min(at, max(0.0, duration_s - 0.05))
    clip_duration = min(clip_seconds, duration_s)
    half = clip_duration / 2.0
    clip_start = max(0.0, min(clamped_at - half, duration_s - clip_duration))
    offset = max(0.0, clamped_at - clip_start)
    return (round(clip_start, 3), round(clip_duration, 3), round(offset, 3))


# Minimal 5x7 uppercase bitmap font (each row is 5 bits, MSB on the left).
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    "_": (0, 0, 0, 0, 0, 0, 31),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "/": (1, 2, 4, 4, 8, 16, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (14, 16, 30, 17, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 18, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}


def render_label_png(
    text: str,
    width: int,
    height: int = 32,
    *,
    bg: tuple[int, int, int] = (23, 26, 33),
    fg: tuple[int, int, int] = (232, 234, 240),
) -> bytes:
    """Render a solid banner PNG with centered crisp 2x bitmap text (no external deps)."""
    if width < 2 or height < 10:
        raise ValueError("label PNG dimensions are too small")
    label = text.upper()
    scale = 2 if height >= 20 else 1
    glyph_w = 5 * scale
    glyph_h = 7 * scale
    step = 6 * scale
    total_text_w = max(0, len(label) * step - scale)
    start_x = max(4, (width - total_text_w) // 2)
    start_y = max(1, (height - glyph_h) // 2)

    pixels = bytearray(bytes(bg) * (width * height))
    for index, ch in enumerate(label):
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        gx = start_x + index * step
        if gx + glyph_w > width - 2:
            break
        for row_idx, bits in enumerate(glyph):
            for col_idx in range(5):
                if bits & (1 << (4 - col_idx)):
                    for dy in range(scale):
                        py = start_y + row_idx * scale + dy
                        if py >= height:
                            continue
                        for dx in range(scale):
                            px = gx + col_idx * scale + dx
                            if px < width:
                                offset = (py * width + px) * 3
                                pixels[offset : offset + 3] = bytes(fg)

    rows = bytearray()
    row_bytes = width * 3
    for y in range(height):
        rows.append(0)
        rows.extend(pixels[y * row_bytes : (y + 1) * row_bytes])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _png_chunk(b"IEND", b"")
    )


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def render_lab_html(
    title: str,
    metadata: str,
    panels: Sequence[tuple[str, str]],
) -> str:
    """Return a self-contained HTML page with a synchronized split-slider viewer.

    ``panels`` is a sequence of ``(label, relative_png_filename)`` pairs.
    """
    if len(panels) < 2:
        raise ValueError("lab HTML requires at least two panels to compare")
    escaped_title = html.escape(title)
    escaped_meta = html.escape(metadata)
    options_left = "\n".join(
        f'<option value="{html.escape(src)}"{" selected" if idx == 0 else ""}>'
        f"{html.escape(label)}</option>"
        for idx, (label, src) in enumerate(panels)
    )
    default_right = len(panels) - 1
    options_right = "\n".join(
        f'<option value="{html.escape(src)}"{" selected" if idx == default_right else ""}>'
        f"{html.escape(label)}</option>"
        for idx, (label, src) in enumerate(panels)
    )
    first_src = html.escape(panels[0][1])
    last_src = html.escape(panels[default_right][1])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{
    margin: 0; padding: 24px; background: #0F1115; color: #E8EAF0;
    font-family: Inter, "Segoe UI", system-ui, sans-serif;
  }}
  h1 {{ margin: 0 0 6px; font-size: 20px; }}
  .meta {{ color: #9AA3B2; font-size: 13px; margin-bottom: 16px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 16px;
  }}
  select, label {{
    background: #171A21; color: #E8EAF0; border: 1px solid #2A303C;
    border-radius: 8px; padding: 6px 10px; font-size: 14px;
  }}
  .stage {{
    position: relative; display: inline-block; overflow: hidden;
    border: 1px solid #2A303C; border-radius: 12px; background: #171A21;
    user-select: none; max-width: 100%;
  }}
  .stage img {{ display: block; max-width: 100%; height: auto; }}
  .pixelated img {{ image-rendering: pixelated; }}
  .overlay {{
    position: absolute; inset: 0; overflow: hidden; width: 50%;
    border-right: 2px solid #FF7AA2;
  }}
  .slider {{ width: 100%; margin-top: 12px; accent-color: #FF7AA2; }}
</style>
</head>
<body>
  <h1>{escaped_title}</h1>
  <div class="meta">{escaped_meta}</div>
  <div class="controls">
    <label>Left: <select id="leftSel">{options_left}</select></label>
    <label>Right: <select id="rightSel">{options_right}</select></label>
    <label><input type="checkbox" id="pixelChk" checked> Nearest-neighbour pixels</label>
  </div>
  <div class="stage pixelated" id="stage">
    <img id="rightImg" src="{last_src}" alt="Right variant">
    <div class="overlay" id="overlay">
      <img id="leftImg" src="{first_src}" alt="Left variant">
    </div>
  </div>
  <div>
    <input class="slider" id="split" type="range" min="0" max="100" value="50">
  </div>
  <script>
    const leftSel = document.getElementById("leftSel");
    const rightSel = document.getElementById("rightSel");
    const leftImg = document.getElementById("leftImg");
    const rightImg = document.getElementById("rightImg");
    const overlay = document.getElementById("overlay");
    const split = document.getElementById("split");
    const stage = document.getElementById("stage");
    const pixelChk = document.getElementById("pixelChk");
    const setSplit = (pct) => {{
      const clamped = Math.max(0, Math.min(100, pct));
      split.value = clamped;
      overlay.style.width = clamped + "%";
    }};
    leftSel.addEventListener("change", () => {{ leftImg.src = leftSel.value; }});
    rightSel.addEventListener("change", () => {{ rightImg.src = rightSel.value; }});
    split.addEventListener("input", () => setSplit(Number(split.value)));
    pixelChk.addEventListener("change", () => {{
      stage.classList.toggle("pixelated", pixelChk.checked);
    }});
    stage.addEventListener("pointermove", (ev) => {{
      if (ev.buttons !== 1) return;
      const rect = stage.getBoundingClientRect();
      setSplit(((ev.clientX - rect.left) / rect.width) * 100);
    }});
  </script>
</body>
</html>
"""
