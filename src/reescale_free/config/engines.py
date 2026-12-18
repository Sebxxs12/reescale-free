"""Pinned external AI engine releases (versions, official URLs and SHA-256 hashes)."""

from __future__ import annotations

from ..domain.models import EngineRelease

REALESRGAN_VERSION = "v0.2.5.0"

REALESRGAN_RELEASES: dict[str, EngineRelease] = {
    "win32": EngineRelease(
        name="realesrgan-ncnn-vulkan",
        version=REALESRGAN_VERSION,
        platform="win32",
        url=(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/"
            "v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
        ),
        size_bytes=45_474_481,
        sha256="abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d",
        executable_name="realesrgan-ncnn-vulkan.exe",
    ),
    "linux": EngineRelease(
        name="realesrgan-ncnn-vulkan",
        version=REALESRGAN_VERSION,
        platform="linux",
        url=(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/"
            "v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip"
        ),
        size_bytes=46_931_474,
        sha256="e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96",
        executable_name="realesrgan-ncnn-vulkan",
    ),
    "darwin": EngineRelease(
        name="realesrgan-ncnn-vulkan",
        version=REALESRGAN_VERSION,
        platform="darwin",
        url=(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/"
            "v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"
        ),
        size_bytes=51_817_124,
        sha256="e0ad05580abfeb25f8d8fb55aaf7bedf552c375b5b4d9bd3c8d59764d2cc333a",
        executable_name="realesrgan-ncnn-vulkan",
    ),
}


def realesrgan_release_for(platform: str) -> EngineRelease:
    """Return the pinned Real-ESRGAN ncnn-vulkan release for ``platform``."""
    if platform.startswith("win"):
        return REALESRGAN_RELEASES["win32"]
    if platform == "darwin":
        return REALESRGAN_RELEASES["darwin"]
    if platform.startswith("linux"):
        return REALESRGAN_RELEASES["linux"]
    raise ValueError(f"unsupported platform for guided engine install: {platform!r}")
