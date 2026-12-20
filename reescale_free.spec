# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

a = Analysis(
    ["gui_launcher.py"],
    pathex=["src"],
    binaries=[],
    datas=[
        ("src/reescale_free/gui/assets", "reescale_free/gui/assets"),
    ],
    hiddenimports=[
        "PySide6",
        "PySide6.QtSvg",
        "reescale_free.gui.app",
        "reescale_free.gui.i18n",
        "reescale_free.gui.icons",
        "reescale_free.gui.presets",
        "reescale_free.gui.theme",
        "reescale_free.gui.views.main_window",
        "reescale_free.gui.widgets.split_viewer",
        "reescale_free.gui.worker",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="reescale-free",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon="src/reescale_free/gui/assets/icons/app-icon.ico",
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
