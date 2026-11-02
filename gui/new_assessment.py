"""New assessment input screen (Design 10.2 screen 12). Needs PySide6."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDateEdit,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import validation
from area import AreaOfInterest


@dataclass
class AssessmentRequest:
    """A validated request produced when Run is pressed."""

    aoi: AreaOfInterest
    start: date
    end: date
    burn_severity: bool
    recovery: bool


class NewAssessmentPanel(QWidget):
    """Input form for a new assessment, with live validation."""

    assessmentRequested = Signal(AssessmentRequest)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()
        self._connect_signals()
        self._revalidate()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        title = QLabel("New assessment")
        title.setStyleSheet("font-size: 18px; font-weight: 600;")
        subtitle = QLabel("Choose the burnt area and when to look, then run.")
        subtitle.setStyleSheet("color: grey;")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Area
        area_box = QGroupBox("1  Area")
        area_form = QFormLayout(area_box)
        self.north = self._edge_field("54.312")
        self.south = self._edge_field("54.268")
        self.west = self._edge_field("-2.104")
        self.east = self._edge_field("-2.021")
        area_form.addRow("North edge (deg)", self.north)
        area_form.addRow("South edge (deg)", self.south)
        area_form.addRow("West edge (deg)", self.west)
        area_form.addRow("East edge (deg)", self.east)
        layout.addWidget(area_box)

        # When to look
        when_box = QGroupBox("2  When to look")
        when_form = QFormLayout(when_box)
        today = QDate.currentDate()
        self.start_date = self._date_field(today.addDays(-30))
        self.end_date = self._date_field(today)
        when_form.addRow("After the fire, from", self.start_date)
        when_form.addRow("to", self.end_date)
        hint = QLabel("A before-fire image is picked automatically from an earlier year.")
        hint.setStyleSheet("color: grey;")
        hint.setWordWrap(True)
        when_form.addRow(hint)
        layout.addWidget(when_box)

        # What to produce
        produce_box = QGroupBox("3  What to produce")
        produce_layout = QVBoxLayout(produce_box)
        self.burn_severity = QCheckBox("Burn severity")
        self.burn_severity.setChecked(True)
        self.recovery = QCheckBox("Recovery")
        produce_layout.addWidget(self.burn_severity)
        produce_layout.addWidget(self.recovery)
        layout.addWidget(produce_box)

        # Status and Run
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.run_button = QPushButton("Run")
        layout.addWidget(self.run_button)
        layout.addStretch(1)

    def _edge_field(self, default: str) -> QLineEdit:
        field = QLineEdit(default)
        field.setAlignment(Qt.AlignRight)
        return field

    def _date_field(self, value: QDate) -> QDateEdit:
        field = QDateEdit(value)
        field.setCalendarPopup(True)
        field.setDisplayFormat("dd MMM yyyy")
        field.setMaximumDate(QDate.currentDate())
        return field

    def _connect_signals(self) -> None:
        for field in (self.north, self.south, self.west, self.east):
            field.textChanged.connect(self._revalidate)
        for field in (self.start_date, self.end_date):
            field.dateChanged.connect(self._revalidate)
        for box in (self.burn_severity, self.recovery):
            box.toggled.connect(self._revalidate)
        self.run_button.clicked.connect(self._on_run)

    def _collect(self) -> AssessmentRequest:
        """Validate every input and build a request."""
        aoi = AreaOfInterest.from_bbox(
            north=float(self.north.text()),
            south=float(self.south.text()),
            west=float(self.west.text()),
            east=float(self.east.text()),
        )
        start = self.start_date.date().toPython()
        end = self.end_date.date().toPython()
        validation.validate_date_window(start, end)
        if not self.burn_severity.isChecked() and not self.recovery.isChecked():
            raise validation.ValidationError("Choose at least one output to produce.")
        return AssessmentRequest(
            aoi=aoi,
            start=start,
            end=end,
            burn_severity=self.burn_severity.isChecked(),
            recovery=self.recovery.isChecked(),
        )

    def _revalidate(self) -> None:
        """Re-check inputs and enable or disable Run."""
        try:
            request = self._collect()
        except (validation.ValidationError, ValueError) as error:
            self.status.setText(str(error) or "Please enter a valid area.")
            self.status.setStyleSheet("color: #b00020;")
            self.run_button.setEnabled(False)
            return
        self.status.setText(
            f"{request.aoi.area_ha():,.0f} ha inside the UK. Ready to run."
        )
        self.status.setStyleSheet("color: #0a7d28;")
        self.run_button.setEnabled(True)

    def _on_run(self) -> None:
        try:
            request = self._collect()
        except (validation.ValidationError, ValueError):
            return
        self.assessmentRequested.emit(request)
