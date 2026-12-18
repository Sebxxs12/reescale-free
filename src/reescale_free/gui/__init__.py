"""Desktop GUI package for reescale_free."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import main as main
    from .views.main_window import ReescaleMainWindow as ReescaleMainWindow
    from .views.main_window import _open_path as _open_path
    from .worker import UpscaleWorker as UpscaleWorker

__all__ = ["ReescaleMainWindow", "UpscaleWorker", "_open_path", "main"]


def __getattr__(name: str) -> Any:
    if name == "main":
        from .app import main

        return main
    if name == "ReescaleMainWindow":
        from .views.main_window import ReescaleMainWindow

        return ReescaleMainWindow
    if name == "_open_path":
        from .views.main_window import _open_path

        return _open_path
    if name == "UpscaleWorker":
        from .worker import UpscaleWorker

        return UpscaleWorker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
