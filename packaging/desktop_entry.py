"""PyInstaller entry point for the macOS desktop bundle."""

from paper_search.desktop import main

if __name__ == "__main__":
    raise SystemExit(main())
