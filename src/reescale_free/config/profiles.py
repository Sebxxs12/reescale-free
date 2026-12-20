"""Load defaults and named profiles from a TOML configuration file."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..domain.filters import COLOR_MATRIX_MODES, normalize_denoise
from ..domain.models import ENGINE_AUTO, SCALE_AUTO, JobSettings

try:
    tomllib = importlib.import_module("tomllib")
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 only
    tomllib = importlib.import_module("tomli")


class ConfigError(RuntimeError):
    """Raised when configuration cannot be loaded or validated."""


DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "dvd-anime": {
        "target_height": 1080,
        "engine": "auto",
        "model": "realesr-animevideov3",
        "scale": 0,
        "codec": "libx265",
        "crf": 20,
        "deinterlace": "auto",
        "denoise": False,
    },
    "web-anime": {
        "target_height": 1080,
        "engine": "auto",
        "model": "realesr-animevideov3",
        "scale": 0,
        "codec": "libx265",
        "crf": 18,
        "deinterlace": "off",
        "denoise": False,
        "deband": False,
    },
    "web-anime-compressed": {
        "target_height": 1080,
        "engine": "auto",
        "model": "realesr-animevideov3",
        "scale": 0,
        "codec": "libx265",
        "crf": 19,
        "deinterlace": "off",
        "denoise": "medium",
        "deband": True,
    },
    "fast": {
        "target_height": 720,
        "engine": "lanczos",
        "codec": "libx264",
        "crf": 24,
        "deinterlace": "off",
        "denoise": False,
    },
    "quality": {
        "target_height": 1080,
        "engine": "realesrgan",
        "model": "realesr-animevideov3",
        "scale": 4,
        "codec": "libx265",
        "crf": 18,
        "deinterlace": "auto",
        "denoise": True,
    },
}


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open("rb") as handle:
            value = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"could not load config file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"config file must contain a TOML table: {path}")
    return value


def resolve_settings(
    cli_overrides: dict[str, Any],
    *,
    config_path: Path | None = None,
    profile: str | None = None,
) -> JobSettings:
    defaults = dict(DEFAULT_PROFILES.get("quality", {}))
    defaults = {
        "target_height": 1080,
        "engine": "auto",
        "model": "realesr-animevideov3",
        "scale": 0,
        "codec": "libx265",
        "crf": 20,
        "deinterlace": "auto",
        "denoise": False,
        "deband": False,
        "gpu_id": 0,
        "tile_size": 0,
        "frame_format": "png",
        "chunk_size": 1000,
    }

    config: dict[str, Any] = {}
    if config_path is not None:
        config = load_config(config_path)
    config_defaults = config.get("defaults", {})
    if not isinstance(config_defaults, dict):
        raise ConfigError("[defaults] must be a TOML table")
    defaults.update(config_defaults)

    if profile is not None:
        profiles = config.get("profiles", {})
        if not isinstance(profiles, dict):
            raise ConfigError("[profiles] must be a TOML table")
        profile_values = profiles.get(profile)
        if profile_values is None:
            profile_values = DEFAULT_PROFILES.get(profile)
        if profile_values is None:
            raise ConfigError(f"unknown profile: {profile}")
        if not isinstance(profile_values, dict):
            raise ConfigError(f"profile '{profile}' must be a TOML table")
        defaults.update(profile_values)

    overrides = {key: value for key, value in cli_overrides.items() if value is not None}
    defaults.update(overrides)
    settings = JobSettings(
        **{key: defaults[key] for key in JobSettings.__dataclass_fields__ if key in defaults}
    )
    return _validate_settings(settings)


def merge_profile(
    base: JobSettings,
    profile_values: dict[str, Any],
) -> JobSettings:
    updates = {key: value for key, value in profile_values.items() if hasattr(base, key)}
    try:
        return replace(base, **updates)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid profile override: {exc}") from exc


def _validate_settings(settings: JobSettings) -> JobSettings:
    if settings.target_height < 2 or settings.target_height % 2:
        raise ConfigError("target_height must be an even integer of at least 2")
    if settings.engine not in {ENGINE_AUTO, "lanczos", "realesrgan"}:
        raise ConfigError("engine must be auto, lanczos or realesrgan")
    if settings.scale not in {SCALE_AUTO, 2, 3, 4}:
        raise ConfigError("scale must be auto (0), 2, 3, or 4")
    if settings.codec not in {"libx264", "libx265", "hevc_nvenc", "h264_nvenc"}:
        raise ConfigError("codec must be libx264, libx265, hevc_nvenc, or h264_nvenc")
    if not 0 <= settings.crf <= 51:
        raise ConfigError("crf must be between 0 and 51")
    if settings.deinterlace not in {"auto", "off", "force"}:
        raise ConfigError("deinterlace must be auto, off, or force")
    try:
        normalize_denoise(settings.denoise)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if settings.color_matrix not in COLOR_MATRIX_MODES:
        raise ConfigError("color_matrix must be auto, bt601, or bt709")
    if settings.gpu_id < 0:
        raise ConfigError("gpu_id must be zero or greater")
    if settings.tile_size < 0:
        raise ConfigError("tile_size must be zero or greater")
    if settings.frame_format not in {"png", "jpg"}:
        raise ConfigError("frame_format must be png or jpg")
    if settings.chunk_size < 1:
        raise ConfigError("chunk_size must be one or greater")
    return settings
