from __future__ import annotations

from app.ui.qt import QLabel, QVBoxLayout, QWidget


class ReviewPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Revisao"))
        layout.addWidget(QLabel("As deteccoes aceitas aparecem na tabela principal."))
        layout.addStretch()
