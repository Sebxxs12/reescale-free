"""Minimal internationalization catalogues (English and Spanish)."""

from __future__ import annotations

DEFAULT_LANG = "en"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "es")

CATALOGUES: dict[str, dict[str, str]] = {
    "en": {
        "app.title": "REESCALE FREE",
        "app.subtitle": "Upscale, interpolate and export media",
        "input.placeholder": "Drop a video here or choose an input...",
        "input.choose": "Choose video",
        "preview.original": "Original",
        "preview.result": "Result",
        "control.engine": "Engine",
        "control.target": "Target",
        "control.codec": "Codec",
        "control.crf": "CRF",
        "control.interpolation": "Interpolation",
        "output.placeholder": "Output file...",
        "output.choose": "Choose output",
        "action.start": "Start upscale",
        "action.open_result": "Open result",
        "action.open_folder": "Open folder",
        "status.ready": "Ready",
        "status.starting": "Starting...",
        "status.complete": "Complete",
        "status.failed": "Failed",
        "dialog.missing_input.title": "Missing input",
        "dialog.missing_input.body": "Choose a source video first.",
        "dialog.missing_output.title": "Missing output",
        "dialog.missing_output.body": "Choose an output file first.",
        "dialog.failed.title": "Upscale failed",
    },
    "es": {
        "app.title": "REESCALE FREE",
        "app.subtitle": "Reescala, interpola y exporta video",
        "input.placeholder": "Arrastra un video aquí o elige un archivo...",
        "input.choose": "Elegir video",
        "preview.original": "Original",
        "preview.result": "Resultado",
        "control.engine": "Motor",
        "control.target": "Objetivo",
        "control.codec": "Códec",
        "control.crf": "CRF",
        "control.interpolation": "Interpolación",
        "output.placeholder": "Archivo de salida...",
        "output.choose": "Elegir salida",
        "action.start": "Iniciar reescalado",
        "action.open_result": "Abrir resultado",
        "action.open_folder": "Abrir carpeta",
        "status.ready": "Listo",
        "status.starting": "Iniciando...",
        "status.complete": "Completado",
        "status.failed": "Error",
        "dialog.missing_input.title": "Falta el archivo de entrada",
        "dialog.missing_input.body": "Elige un video de origen primero.",
        "dialog.missing_output.title": "Falta el archivo de salida",
        "dialog.missing_output.body": "Elige un archivo de salida primero.",
        "dialog.failed.title": "Error al reescalar",
    },
}


def tr(key: str, lang: str = DEFAULT_LANG) -> str:
    """Look up a UI string by key, falling back to English and then the key itself."""
    catalogue = CATALOGUES.get(lang, CATALOGUES[DEFAULT_LANG])
    if key in catalogue:
        return catalogue[key]
    return CATALOGUES[DEFAULT_LANG].get(key, key)
