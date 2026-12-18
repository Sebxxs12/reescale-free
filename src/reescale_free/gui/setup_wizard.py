"""Standalone Windows Setup Wizard for reescale_free (installs app, shortcuts, FFmpeg & AI)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from PySide6.QtCore import QObject, QThread, Signal
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - optional GUI dependency
    raise ImportError(
        'PySide6 is required for the setup wizard; install it with `pip install -e ".[gui]"`'
    ) from exc

from ..adapters.downloader import UrllibFileDownloader
from ..adapters.runner import SubprocessRunner
from ..adapters.userdata import engine_dir
from ..app.installer import install_realesrgan
from ..config.engines import realesrgan_release_for
from .bgm import BgmPlayer
from .icons import ICONS_DIR, app_icon, load_pixmap
from .theme import DARK, build_qss, load_fonts
from .worker import REALESRGAN_BINARY, detect_missing_dependencies


def default_install_dir() -> Path:
    """Default per-user Windows install folder (no admin rights required)."""
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / "AppData" / "Local"
    return root / "Programs" / "reescale-free"


def bundled_app_exe() -> Path | None:
    """Locate the embedded ``reescale-free.exe`` inside the PyInstaller setup bundle."""
    meipass = getattr(sys, "_MEIPASS", None)
    candidates: list[Path] = []
    if isinstance(meipass, str):
        candidates.append(Path(meipass) / "payload" / "reescale-free.exe")
    candidates.append(Path(__file__).resolve().parents[3] / "dist" / "reescale-free.exe")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _create_windows_shortcut(link_path: Path, target_exe: Path, icon_path: Path) -> None:
    """Create a Windows ``.lnk`` shortcut via PowerShell WScript.Shell (argument list)."""
    if sys.platform != "win32":
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    ps_script = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($args[0]);"
        "$s.TargetPath=$args[1];"
        "$s.WorkingDirectory=$args[2];"
        "$s.IconLocation=$args[3];"
        "$s.Description='reescale_free - Anime AI Upscaler';"
        "$s.Save()"
    )
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            ps_script,
            str(link_path),
            str(target_exe),
            str(target_exe.parent),
            str(icon_path),
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )


class FullInstallWorker(QObject):
    """Performs full installation off the UI thread."""

    progress = Signal(int, str)
    finished = Signal(str)  # installed exe path
    failed = Signal(str)

    def __init__(
        self,
        *,
        install_dir: Path,
        create_desktop_shortcut: bool,
        install_ffmpeg: bool,
        install_ai: bool,
    ) -> None:
        super().__init__()
        self.install_dir = install_dir
        self.create_desktop_shortcut = create_desktop_shortcut
        self.install_ffmpeg = install_ffmpeg
        self.install_ai = install_ai

    def run(self) -> None:
        try:
            self.install_dir.mkdir(parents=True, exist_ok=True)
            installed_exe = self.install_dir / "reescale-free.exe"
            installed_ico = self.install_dir / "app-icon.ico"

            # 1. Copy application executable and icon
            self.progress.emit(10, "Copiando reescale-free.exe...")
            src_exe = bundled_app_exe()
            if src_exe is not None:
                shutil.copy2(src_exe, installed_exe)
            src_ico = ICONS_DIR / "app-icon.ico"
            if src_ico.is_file():
                shutil.copy2(src_ico, installed_ico)

            # 2. Create Start Menu and optional Desktop shortcuts with our custom icon
            if sys.platform == "win32" and installed_exe.is_file():
                self.progress.emit(20, "Creando accesos directos...")
                icon_ref = installed_ico if installed_ico.is_file() else installed_exe
                start_menu = (
                    Path(os.environ.get("APPDATA", str(Path.home())))
                    / "Microsoft"
                    / "Windows"
                    / "Start Menu"
                    / "Programs"
                    / "reescale_free.lnk"
                )
                _create_windows_shortcut(start_menu, installed_exe, icon_ref)
                if self.create_desktop_shortcut:
                    desktop = Path.home() / "Desktop" / "reescale_free.lnk"
                    _create_windows_shortcut(desktop, installed_exe, icon_ref)

            # 3. Install FFmpeg if missing
            if self.install_ffmpeg:
                self.progress.emit(30, "Instalando FFmpeg (winget)...")
                if sys.platform.startswith("win"):
                    res = SubprocessRunner().run(
                        (
                            "winget",
                            "install",
                            "--id",
                            "Gyan.FFmpeg",
                            "--exact",
                            "--accept-source-agreements",
                            "--accept-package-agreements",
                        ),
                        timeout=300.0,
                    )
                    if not res.ok:
                        raise RuntimeError(
                            "No se pudo instalar FFmpeg automáticamente con winget.\n"
                            "Ejecuta `winget install --id Gyan.FFmpeg --exact` en PowerShell."
                        )

            # 4. Download & verify Real-ESRGAN + anime models
            if self.install_ai:
                release = realesrgan_release_for(sys.platform)
                dest = engine_dir(REALESRGAN_BINARY)
                if dest is None:
                    raise RuntimeError("No se pudo resolver la carpeta de datos del usuario")
                self.progress.emit(45, f"Descargando Real-ESRGAN {release.version} + modelos...")

                def on_dl(done: int, total: int) -> None:
                    expected = total or release.size_bytes
                    pct = 45 + round(min(1.0, done / max(expected, 1)) * 48)
                    self.progress.emit(
                        pct,
                        f"Descargando motor IA + modelos · "
                        f"{done / 1024 / 1024:.1f}/{expected / 1024 / 1024:.1f} MiB",
                    )

                install_realesrgan(
                    release,
                    dest,
                    downloader=UrllibFileDownloader(),
                    progress=on_dl,
                )
                self.progress.emit(96, "SHA-256 verificado y modelos instalados")

            self.progress.emit(100, "¡Instalación completada! · 完了")
            self.finished.emit(str(installed_exe))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class SetupWizardWindow(QMainWindow):
    """Sakura-themed Windows installer window with original anime-style BGM."""

    def __init__(self, *, autoplay_bgm: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Instalador · reescale_free")
        self.setFixedSize(560, 520)
        self.setWindowIcon(app_icon(DARK.accent))
        self.bgm = BgmPlayer()
        self.worker_thread: QThread | None = None
        self.worker: FullInstallWorker | None = None
        self.installed_exe: Path | None = None
        load_fonts()
        self.setStyleSheet(build_qss(DARK))
        self._build_ui()
        if autoplay_bgm:
            self.bgm.start()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(24, 22, 24, 22)
        root.setSpacing(14)

        # Header with mute toggle
        top = QHBoxLayout()
        title = QLabel("reescale_free · Setup")
        title.setObjectName("title")
        self.mute_button = QPushButton("Música: ON")
        self.mute_button.clicked.connect(self.toggle_bgm)
        top.addWidget(title, 1)
        top.addWidget(self.mute_button)
        root.addLayout(top)

        # Hero card with original geometric fox-spirit mascot
        hero = QFrame()
        hero.setObjectName("card")
        hero_row = QHBoxLayout(hero)
        hero_row.setContentsMargins(16, 14, 16, 14)
        hero_row.setSpacing(14)
        mascot = QLabel()
        mascot.setPixmap(load_pixmap("mascot", DARK.accent, size=76))
        hero_row.addWidget(mascot)
        info_col = QVBoxLayout()
        info_col.setSpacing(4)
        headline = QLabel("Instalación completa en 1 clic")
        headline.setStyleSheet("font-size: 16px; font-weight: 700;")
        desc = QLabel(
            f"Destino: {default_install_dir()}\n"
            "Instala la app, accesos directos, FFmpeg y Real-ESRGAN + modelos anime."
        )
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        info_col.addWidget(headline)
        info_col.addWidget(desc)
        hero_row.addLayout(info_col, 1)
        root.addWidget(hero)

        # Component checkboxes
        missing_ffmpeg, missing_ai = detect_missing_dependencies()
        opts = QFrame()
        opts.setObjectName("card")
        opts_layout = QVBoxLayout(opts)
        opts_layout.setContentsMargins(16, 12, 16, 12)
        opts_layout.setSpacing(8)

        self.chk_desktop = QCheckBox("Crear acceso directo en el Escritorio (con icono)")
        self.chk_desktop.setChecked(True)
        self.chk_ffmpeg = QCheckBox(
            "Instalar FFmpeg automáticamente (winget)"
            + ("" if missing_ffmpeg else " · ya detectado")
        )
        self.chk_ffmpeg.setChecked(missing_ffmpeg)
        self.chk_ai = QCheckBox(
            "Descargar Real-ESRGAN + modelos anime (~43.4 MiB, SHA-256 verificado)"
            + ("" if missing_ai else " · ya detectado")
        )
        self.chk_ai.setChecked(missing_ai)
        opts_layout.addWidget(self.chk_desktop)
        opts_layout.addWidget(self.chk_ffmpeg)
        opts_layout.addWidget(self.chk_ai)
        root.addWidget(opts)

        # Progress & status
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.status = QLabel("Listo para instalar · 待機中")
        self.status.setObjectName("status")
        root.addWidget(self.status)

        root.addStretch()

        # Action buttons
        actions = QHBoxLayout()
        actions.addStretch()
        self.launch_button = QPushButton("Abrir reescale_free")
        self.launch_button.setObjectName("primary")
        self.launch_button.setVisible(False)
        self.launch_button.clicked.connect(self.launch_installed_app)

        self.install_button = QPushButton("Instalar ahora")
        self.install_button.setObjectName("primary")
        self.install_button.clicked.connect(self.start_install)
        actions.addWidget(self.install_button)
        actions.addWidget(self.launch_button)
        root.addLayout(actions)

        self.setCentralWidget(central)

    def toggle_bgm(self) -> None:
        muted = self.bgm.toggle_mute()
        self.mute_button.setText("Música: OFF" if muted else "Música: ON")

    def start_install(self) -> None:
        self.install_button.setEnabled(False)
        self.progress.setValue(2)
        self.status.setText("Iniciando instalación · 処理中")

        self.worker_thread = QThread(self)
        self.worker = FullInstallWorker(
            install_dir=default_install_dir(),
            create_desktop_shortcut=self.chk_desktop.isChecked(),
            install_ffmpeg=self.chk_ffmpeg.isChecked(),
            install_ai=self.chk_ai.isChecked(),
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker_thread.start()

    def _on_progress(self, pct: int, message: str) -> None:
        self.progress.setValue(pct)
        self.status.setText(message)

    def _on_finished(self, exe_path: str) -> None:
        self.installed_exe = Path(exe_path)
        self.progress.setValue(100)
        self.status.setText("¡Instalación completa! · 完了")
        self.install_button.setVisible(False)
        self.launch_button.setVisible(True)
        if self.worker_thread is not None:
            self.worker_thread.quit()

    def _on_failed(self, message: str) -> None:
        self.install_button.setEnabled(True)
        self.status.setText("Error en la instalación · エラー")
        QMessageBox.critical(self, "Error de instalación", message)
        if self.worker_thread is not None:
            self.worker_thread.quit()

    def launch_installed_app(self) -> None:
        self.bgm.stop()
        if self.installed_exe is not None and self.installed_exe.is_file():
            subprocess.Popen([str(self.installed_exe)], cwd=str(self.installed_exe.parent))
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.bgm.stop()
        super().closeEvent(event)


def main() -> int:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "Sebxxs12.ReescaleFree.Setup"
            )
        except (AttributeError, OSError):
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    if isinstance(app, QApplication):
        app.setWindowIcon(app_icon(DARK.accent))
    window = SetupWizardWindow(autoplay_bgm=True)
    window.show()
    return int(app.exec())
