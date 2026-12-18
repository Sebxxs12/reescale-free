"""Decide which upscaling engine a job will really use."""

from __future__ import annotations

from dataclasses import dataclass

from ..domain.models import ENGINE_AUTO
from ..ports import ToolLocator


@dataclass(frozen=True)
class EngineChoice:
    """The engine to run, plus a line telling the user what was chosen and why."""

    engine: str  # "realesrgan" or "lanczos"
    realesrgan_path: str | None
    message: str
    fell_back: bool = False  # True when "auto" had to settle for Lanczos


def resolve_engine(
    requested: str,
    locator: ToolLocator,
    *,
    binary_name: str,
    env_var: str,
    explicit_path: str | None = None,
    env_path: str | None = None,
) -> EngineChoice:
    """Turn ``auto`` / ``realesrgan`` / ``lanczos`` into the engine that will actually run.

    ``auto`` uses Real-ESRGAN when its binary can be found and otherwise falls back to
    Lanczos with a loud warning: Lanczos only resizes, so the output looks no better than
    what a video player does when it stretches the original.
    """
    spec = explicit_path or env_path or binary_name

    if requested == "lanczos":
        return EngineChoice("lanczos", None, "Engine: Lanczos (classic resize, adds no detail)")

    if requested == "realesrgan":
        path = explicit_path or env_path or locator.which(binary_name)
        label = f"Real-ESRGAN ({path})" if path else "Real-ESRGAN"
        return EngineChoice("realesrgan", path, f"Engine: {label}")

    if requested != ENGINE_AUTO:
        raise ValueError(f"unknown engine: {requested}")

    found = locator.which(spec)
    if found is not None:
        return EngineChoice("realesrgan", found, f"Engine: auto -> Real-ESRGAN ({found})")
    return EngineChoice(
        "lanczos",
        None,
        f"WARNING: {binary_name} was not found (looked for: {spec}). Using Lanczos, which "
        "only resizes and adds no detail. Install it and pass --realesrgan-path or set "
        f"{env_var} to get AI upscaling.",
        fell_back=True,
    )
