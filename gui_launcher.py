"""PyInstaller entry point that imports the GUI as a package module."""

from reescale_free.gui import main

if __name__ == "__main__":
    raise SystemExit(main())
