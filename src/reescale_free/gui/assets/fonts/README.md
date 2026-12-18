# Bundled Fonts (Optional)

Drop **Inter** and **Noto Sans JP** `.ttf` or `.otf` font files (both licensed
under SIL Open Font License 1.1) together with their `OFL.txt` licence files
into this directory.

At startup, `reescale_free.gui.theme.load_fonts()` automatically registers every
`.ttf` / `.otf` file found here with Qt. When no font files are bundled, the UI
falls back cleanly to `"Segoe UI"` / system sans-serif.
