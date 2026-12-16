"""Main window and background worker (Design 6.3 MainWindow and Worker). Needs PySide6.

The New assessment form is on the left and the results on the right. The
assessment runs in a QThread so the window stays responsive; the status bar
names the current step and has a Cancel button.
"""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QThread, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from catalogue import CatalogueError
from config import Config
from gui.new_assessment import AssessmentRequest, NewAssessmentPanel
from pipeline import AssessmentResult, Cancelled, Pipeline
from report import DISCLAIMER, ReportError, class_image
from stack import ProcessingError


class Worker(QThread):
    """Runs one assessment off the interface thread."""

    progress = Signal(int, int, str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, config: Config, request: AssessmentRequest) -> None:
        super().__init__()
        self.config = config
        self.request = request
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            pipeline = Pipeline(self.config, progress=self.progress.emit,
                                is_cancelled=lambda: self._cancel)
            result = pipeline.run_assessment(self.request.aoi, self.request.start,
                                             self.request.end, recovery=self.request.recovery)
            self.succeeded.emit(result)
        except Cancelled:
            self.failed.emit("Cancelled.")
        except (ProcessingError, CatalogueError, ReportError) as error:
            self.failed.emit(str(error))
        except Exception as error:  # shown to the user rather than crashing the window
            self.failed.emit(f"Something went wrong: {error}")


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.horizontalHeader().setStretchLastSection(False)
    return table


def _fill(table: QTableWidget, rows: list[list[str]]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            if c:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(r, c, item)
    table.resizeColumnsToContents()
    table.setFixedHeight(table.horizontalHeader().height() + 4
                         + sum(table.rowHeight(r) for r in range(table.rowCount())))


class ResultsPanel(QWidget):
    """Verdict, severity map, area table and recovery table."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        title = QLabel("Results")
        title.setStyleSheet("font-size: 18px; font-weight: 600;")
        layout.addWidget(title)
        self.verdict = QLabel("Run an assessment to see results here.")
        self.verdict.setWordWrap(True)
        self.verdict.setStyleSheet("font-size: 14px;")
        layout.addWidget(self.verdict)
        self.images = QLabel()
        self.images.setStyleSheet("color: grey;")
        self.images.setWordWrap(True)
        layout.addWidget(self.images)
        self.map = QLabel()
        self.map.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.map)
        self.areas = _table(["Severity class", "Hectares", "+/- ha", "Share of burnt"])
        layout.addWidget(self.areas)
        self.recovery_title = QLabel("Recovery relative to the control area")
        self.recovery_title.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.recovery_title)
        self.recovery = _table(["Image date", "Difference from control", "Recovered"])
        layout.addWidget(self.recovery)
        self.recovery_note = QLabel()
        self.recovery_note.setWordWrap(True)
        layout.addWidget(self.recovery_note)
        self.open_folder = QPushButton("Open output folder (PDF, GeoTIFF, GeoJSON, CSV)")
        self.open_folder.clicked.connect(self._open_folder)
        layout.addWidget(self.open_folder)
        layout.addStretch(1)
        self._folder: str | None = None
        self.clear()

    def clear(self) -> None:
        for widget in (self.map, self.areas, self.recovery_title, self.recovery,
                       self.recovery_note, self.open_folder):
            widget.setVisible(False)

    def show_result(self, result: AssessmentResult) -> None:
        colour = "#b00020" if result.fire_confirmed else "#0a7d28"
        self.verdict.setText(result.verdict)
        self.verdict.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {colour};")
        self.images.setText(
            f"After-fire image: {result.post_record.sensor}, {result.post_record.acq_date}. "
            f"Before-fire image(s): {', '.join(result.baseline.dates)}."
        )

        rgb = (class_image(result.classes) * 255).astype(np.uint8)
        height, width, _ = rgb.shape
        image = QImage(rgb.tobytes(), width, height, 3 * width, QImage.Format_RGB888).copy()
        self.map.setPixmap(QPixmap.fromImage(image).scaled(
            520, 520, Qt.KeepAspectRatio, Qt.FastTransformation))
        self.map.setVisible(True)

        _fill(self.areas, [
            [row.name, f"{row.hectares:,.1f}", f"{row.uncertainty:,.1f}",
             f"{row.share_pct:.1f}%" if row.share_pct else "-"]
            for row in result.summary
        ] + [["Total burnt", f"{result.burnt_ha:,.1f}", f"{result.burnt_unc_ha:,.1f}", ""]])
        self.areas.setVisible(True)

        has_curve = bool(result.recovery)
        if has_curve:
            _fill(self.recovery, [[day.strftime("%d %b %Y"), f"{d:+.3f}", f"{pct:.0f}%"]
                                  for day, d, pct in result.recovery])
        self.recovery_title.setVisible(has_curve)
        self.recovery.setVisible(has_curve)
        notes = ([result.recovery_note] if result.recovery_note else []) + result.notes
        self.recovery_note.setText("\n".join(notes))
        self.recovery_note.setVisible(bool(notes))

        self._folder = os.path.dirname(result.outputs[-1]) if result.outputs else None
        self.open_folder.setVisible(self._folder is not None)

    def _open_folder(self) -> None:
        if self._folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._folder))


class MainWindow(QMainWindow):
    """The application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Wildfire Burn Analysis - New assessment")
        self.config = Config.load()
        self.worker: Worker | None = None

        central = QWidget()
        outer = QVBoxLayout(central)
        banner = QLabel(f"⚠ {DISCLAIMER}")
        banner.setStyleSheet("background: #fff3b0; color: #5c4700; padding: 6px; "
                             "border: 1px solid #e0c200; font-weight: 600;")
        outer.addWidget(banner)

        splitter = QSplitter(Qt.Horizontal)
        self.form = NewAssessmentPanel()
        self.form.assessmentRequested.connect(self.start)
        splitter.addWidget(self.form)
        self.results = ResultsPanel()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.results)
        splitter.addWidget(scroll)
        splitter.setSizes([420, 700])
        outer.addWidget(splitter, 1)
        self.setCentralWidget(central)

        # Status bar: step name, progress, Cancel.
        status = QWidget()
        row = QHBoxLayout(status)
        row.setContentsMargins(0, 0, 0, 0)
        self.stage = QLabel("Ready.")
        self.bar = QProgressBar()
        self.bar.setRange(0, 7)
        self.bar.setFixedWidth(220)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.stage, 1)
        row.addWidget(self.bar)
        row.addWidget(self.cancel_button)
        self.statusBar().addPermanentWidget(status, 1)

    def start(self, request: AssessmentRequest) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.results.clear()
        self.results.verdict.setText("Working...")
        self.results.verdict.setStyleSheet("font-size: 14px;")
        self.results.images.setText("")
        self.form.run_button.setEnabled(False)
        self.form.run_button.setText("Running...")
        self.cancel_button.setEnabled(True)
        self.worker = Worker(self.config, request)
        self.worker.progress.connect(self.on_progress)
        self.worker.succeeded.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self._reset_controls)
        self.worker.start()

    def cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.stage.setText("Cancelling after the current image...")
            self.cancel_button.setEnabled(False)

    def on_progress(self, step: int, total: int, message: str) -> None:
        self.bar.setRange(0, total)
        self.bar.setValue(step - 1)
        self.stage.setText(f"Step {step} of {total} · {message}")

    def on_finished(self, result: AssessmentResult) -> None:
        self.bar.setValue(self.bar.maximum())
        self.stage.setText("Finished · all steps complete")
        self.results.show_result(result)

    def on_failed(self, message: str) -> None:
        self.bar.setValue(0)
        self.stage.setText("Stopped.")
        self.results.verdict.setText(message)
        self.results.verdict.setStyleSheet("font-size: 14px; color: #b00020;")

    def _reset_controls(self) -> None:
        self.form.run_button.setText("Run")
        self.form._revalidate()
        self.cancel_button.setEnabled(False)

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(5000)
        super().closeEvent(event)
