from __future__ import annotations

from app.ui.qt import (
    DIALOG_CANCEL,
    DIALOG_OK,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QSpinBox,
    QVBoxLayout,
)


class SettingsDialog(QDialog):
    def __init__(self, dpi: int = 180, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Preferencias")
        self.dpi_input = QSpinBox()
        self.dpi_input.setRange(72, 600)
        self.dpi_input.setValue(dpi)

        form = QFormLayout()
        form.addRow("DPI de renderizacao", self.dpi_input)

        buttons = QDialogButtonBox(DIALOG_OK | DIALOG_CANCEL)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def dpi(self) -> int:
        return int(self.dpi_input.value())
