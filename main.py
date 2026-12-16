"""Program entry point. Opens the main window. Needs PySide6.

For the command line instead, see cli.py.
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            "The interface needs PySide6.\n"
            "Install it with:  pip install PySide6",
            file=sys.stderr,
        )
        return 1

    from gui.main_window import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1200, 820)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
