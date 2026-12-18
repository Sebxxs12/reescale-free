"""Internationalization catalogues (English and Spanish) with kana status hints."""

from __future__ import annotations

DEFAULT_LANG = "en"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "es")

CATALOGUES: dict[str, dict[str, str]] = {
    "en": {
        "app.title": "reescale_free",
        "app.subtitle": "Anime AI upscaler · FFmpeg + Real-ESRGAN",
        "drop.headline": "Drop an episode here",
        "drop.hint": "MP4, MKV, MOV, WebM · drop multiple files to build a queue",
        "input.placeholder": "Drop a video here or choose an input...",
        "input.choose": "Choose video",
        "input.change": "Change",
        "preview.original": "Original",
        "preview.result": "Result",
        "preview.frame": "Preview frame",
        "preset.label": "Preset",
        "target.label": "Target resolution",
        "advanced.toggle": "Advanced settings",
        "queue.label": "Queue",
        "queue.remove": "Remove",
        "queue.clear": "Clear",
        "control.engine": "Engine",
        "control.target": "Target",
        "control.codec": "Codec",
        "control.crf": "CRF",
        "control.interpolation": "Interpolation",
        "output.placeholder": "Output file...",
        "output.choose": "Choose output",
        "action.start": "Start upscale",
        "action.upscale": "Upscale",
        "action.check_fix": "Check / Fix",
        "action.open_result": "Open result",
        "action.open_folder": "Open folder",
        "status.ready": "Ready · 待機中",
        "status.starting": "Processing · 処理中",
        "status.complete": "Complete · 完了",
        "status.failed": "Error · エラー",
        "dialog.missing_input.title": "Missing input",
        "dialog.missing_input.body": "Choose a source video first.",
        "dialog.missing_output.title": "Missing output",
        "dialog.missing_output.body": "Choose an output file first.",
        "dialog.failed.title": "Upscale failed",
    },
    "es": {
        "app.title": "reescale_free",
        "app.subtitle": "Reescalador IA para anime · FFmpeg + Real-ESRGAN",
        "drop.headline": "Arrastra un episodio aquí",
        "drop.hint": "MP4, MKV, MOV, WebM · arrastra varios archivos para armar una cola",
        "input.placeholder": "Arrastra un video aquí o elige un archivo...",
        "input.choose": "Elegir video",
        "input.change": "Cambiar",
        "preview.original": "Original",
        "preview.result": "Resultado",
        "preview.frame": "Vista previa (1 frame)",
        "preset.label": "Preset",
        "target.label": "Resolución objetivo",
        "advanced.toggle": "Ajustes avanzados",
        "queue.label": "Cola",
        "queue.remove": "Quitar",
        "queue.clear": "Limpiar",
        "control.engine": "Motor",
        "control.target": "Objetivo",
        "control.codec": "Códec",
        "control.crf": "CRF",
        "control.interpolation": "Interpolación",
        "output.placeholder": "Archivo de salida...",
        "output.choose": "Elegir salida",
        "action.start": "Iniciar reescalado",
        "action.upscale": "Reescalar",
        "action.check_fix": "Verificar / Corregir",
        "action.open_result": "Abrir resultado",
        "action.open_folder": "Abrir carpeta",
        "status.ready": "Listo · 待機中",
        "status.starting": "Procesando · 処理中",
        "status.complete": "Completado · 完了",
        "status.failed": "Error · エラー",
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
