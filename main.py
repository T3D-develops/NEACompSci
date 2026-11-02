"""Program entry point. Launches the New assessment screen. Needs PySide6."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from PySide6.QtWidgets import QApplication, QMainWindow
    except ImportError:
        print(
            "The interface needs PySide6.\n"
            "Install it with:  pip install PySide6",
            file=sys.stderr,
        )
        return 1

    from gui.new_assessment import AssessmentRequest, NewAssessmentPanel

    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("Wildfire Burn Analysis - New assessment")

    panel = NewAssessmentPanel()

    def on_request(request: AssessmentRequest) -> None:
        print(
            f"Run requested: {request.aoi.area_ha():,.0f} ha, "
            f"{request.start} to {request.end}, "
            f"severity={request.burn_severity}, recovery={request.recovery}"
        )

    panel.assessmentRequested.connect(on_request)
    window.setCentralWidget(panel)
    window.resize(460, 620)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
