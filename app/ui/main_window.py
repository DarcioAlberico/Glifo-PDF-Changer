from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import fitz
from app.ui.qt import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
    QAction,
    HEADER_STRETCH,
    ITEM_IS_EDITABLE,
    QRectF,
    exec_app,
)

from app.models import Detection, detections_to_operations
from app.pdf.coordinates import PageGeometry, image_rect_to_pdf
from app.pdf.extractor import detect_unicode_glyphs, inspect_pdf
from app.pdf.renderer import RenderedPage, render_page_png_bytes
from app.replacement.mapping import ReplacementMapping, load_mapping
from app.replacement.redaction import apply_replacements
from app.training.dataset import save_detection_crop
from app.ui.pdf_viewer import PdfPageView
from app.ui.review_panel import ReviewPanel
from app.ui.settings_dialog import SettingsDialog
from app.ui.training_panel import TrainingPanel
from app.vision.inference import detect_contextual_model_glyphs, detect_template_glyphs


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Glifo PDF Changer")
        self.resize(1500, 920)

        self.mapping: ReplacementMapping = load_mapping()
        self.pdf_path: Optional[Path] = None
        self.document: Optional[fitz.Document] = None
        self.current_page_index = 0
        self.current_render: Optional[RenderedPage] = None
        self.current_selection: Optional[Tuple[float, float, float, float]] = None
        self.detections: List[Detection] = []
        self._normal_splitter_sizes: Optional[List[int]] = None

        self.viewer = PdfPageView()
        self.viewer.rect_selected.connect(self._on_rect_selected)

        self.page_list = QListWidget()
        self.page_list.currentRowChanged.connect(self._on_page_changed)

        self.class_combo = QComboBox()
        self.class_combo.addItems(self.mapping.class_names())
        self.class_combo.currentTextChanged.connect(self._sync_replacement_from_class)

        self.replacement_input = QLineEdit()
        self._sync_replacement_from_class(self.class_combo.currentText())

        self.dpi_input = QSpinBox()
        self.dpi_input.setRange(72, 600)
        self.dpi_input.setValue(180)
        self.dpi_input.valueChanged.connect(lambda _: self._render_current_page())

        self.margin_input = QDoubleSpinBox()
        self.margin_input.setRange(0.0, 10.0)
        self.margin_input.setSingleStep(0.25)
        self.margin_input.setValue(0.5)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["redaction", "overlay"])

        self.add_button = QPushButton("Adicionar selecao")
        self.add_button.clicked.connect(self._add_selection)

        self.detect_text_button = QPushButton("Detectar Unicode")
        self.detect_text_button.clicked.connect(self._detect_unicode_text)

        self.detect_template_button = QPushButton("Detectar templates")
        self.detect_template_button.clicked.connect(self._detect_templates)

        self.detect_model_button = QPushButton("Detectar modelo")
        self.detect_model_button.clicked.connect(self._detect_model)

        self.delete_button = QPushButton("Remover deteccao")
        self.delete_button.clicked.connect(self._remove_selected_detection)

        self.export_button = QPushButton("Exportar PDF")
        self.export_button.clicked.connect(self._export_pdf)

        self.detection_table = QTableWidget(0, 6)
        self.detection_table.setHorizontalHeaderLabels(
            ["Pagina", "Classe", "Texto", "Confianca", "Fonte", "Status"]
        )
        self.detection_table.horizontalHeader().setSectionResizeMode(HEADER_STRETCH)
        self.detection_table.itemSelectionChanged.connect(self._on_detection_selected)

        self.status_label = QLabel("Abra um PDF para comecar.")

        self._build_layout()
        self._build_menu()
        self._set_document_actions_enabled(False)

    def closeEvent(self, event) -> None:
        if self.document is not None:
            self.document.close()
        super().closeEvent(event)

    def _build_layout(self) -> None:
        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_detection_panel(), "Substituicoes")
        self.right_tabs.addTab(ReviewPanel(), "Revisao")
        self.right_tabs.addTab(TrainingPanel(), "Treino")

        self.splitter = QSplitter()
        self.splitter.addWidget(self.page_list)
        self.splitter.addWidget(self.viewer)
        self.splitter.addWidget(self.right_tabs)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([110, 1060, 330])

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.addWidget(self.splitter)
        layout.addWidget(self.status_label)
        self.setCentralWidget(root)

    def _build_detection_panel(self) -> QWidget:
        panel = QWidget()
        form = QFormLayout()
        form.addRow("Classe", self.class_combo)
        form.addRow("Substituir por", self.replacement_input)
        form.addRow("DPI", self.dpi_input)
        form.addRow("Margem", self.margin_input)
        form.addRow("Modo", self.mode_combo)

        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.detect_text_button)
        buttons.addWidget(self.detect_template_button)
        buttons.addWidget(self.detect_model_button)

        export_buttons = QHBoxLayout()
        export_buttons.addWidget(self.delete_button)
        export_buttons.addWidget(self.export_button)

        layout = QVBoxLayout(panel)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.detection_table)
        layout.addLayout(export_buttons)
        return panel

    def _build_menu(self) -> None:
        toolbar = QToolBar("Principal")
        self.addToolBar(toolbar)

        open_action = QAction("Abrir", self)
        open_action.triggered.connect(self._open_pdf)
        toolbar.addAction(open_action)

        prev_action = QAction("Anterior", self)
        prev_action.triggered.connect(self._previous_page)
        toolbar.addAction(prev_action)

        next_action = QAction("Proxima", self)
        next_action.triggered.connect(self._next_page)
        toolbar.addAction(next_action)

        toolbar.addSeparator()

        zoom_out_action = QAction("Zoom -", self)
        zoom_out_action.setShortcut("Ctrl+-")
        zoom_out_action.triggered.connect(self._zoom_out)
        toolbar.addAction(zoom_out_action)

        zoom_in_action = QAction("Zoom +", self)
        zoom_in_action.setShortcut("Ctrl++")
        zoom_in_action.triggered.connect(self._zoom_in)
        toolbar.addAction(zoom_in_action)

        zoom_actual_action = QAction("100%", self)
        zoom_actual_action.setShortcut("Ctrl+0")
        zoom_actual_action.triggered.connect(self._zoom_actual)
        toolbar.addAction(zoom_actual_action)

        zoom_fit_action = QAction("Ajustar", self)
        zoom_fit_action.triggered.connect(self._zoom_fit)
        toolbar.addAction(zoom_fit_action)

        toolbar.addSeparator()

        focus_pdf_action = QAction("Foco PDF", self)
        focus_pdf_action.setCheckable(True)
        focus_pdf_action.setShortcut("F11")
        focus_pdf_action.toggled.connect(self._toggle_pdf_focus)
        toolbar.addAction(focus_pdf_action)

        toolbar.addSeparator()

        inspect_action = QAction("Inspecionar", self)
        inspect_action.triggered.connect(self._show_inspection)
        toolbar.addAction(inspect_action)

        settings_action = QAction("Preferencias", self)
        settings_action.triggered.connect(self._open_settings)
        toolbar.addAction(settings_action)

        self.open_action = open_action
        self.prev_action = prev_action
        self.next_action = next_action
        self.zoom_out_action = zoom_out_action
        self.zoom_in_action = zoom_in_action
        self.zoom_actual_action = zoom_actual_action
        self.zoom_fit_action = zoom_fit_action
        self.focus_pdf_action = focus_pdf_action
        self.inspect_action = inspect_action
        self.settings_action = settings_action

    def _set_document_actions_enabled(self, enabled: bool) -> None:
        for widget in [
            self.page_list,
            self.viewer,
            self.class_combo,
            self.replacement_input,
            self.dpi_input,
            self.margin_input,
            self.mode_combo,
            self.add_button,
            self.detect_text_button,
            self.detect_template_button,
            self.detect_model_button,
            self.delete_button,
            self.export_button,
            self.detection_table,
        ]:
            widget.setEnabled(enabled)
        self.prev_action.setEnabled(enabled)
        self.next_action.setEnabled(enabled)
        self.zoom_out_action.setEnabled(enabled)
        self.zoom_in_action.setEnabled(enabled)
        self.zoom_actual_action.setEnabled(enabled)
        self.zoom_fit_action.setEnabled(enabled)
        self.focus_pdf_action.setEnabled(enabled)
        self.inspect_action.setEnabled(enabled)

    def _open_pdf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Abrir PDF", "", "PDF (*.pdf)")
        if not path:
            return
        try:
            if self.document is not None:
                self.document.close()
            self.pdf_path = Path(path)
            self.document = fitz.open(self.pdf_path)
            self.current_page_index = 0
            self.detections = []
            self.page_list.clear()
            for index in range(self.document.page_count):
                self.page_list.addItem(f"Pagina {index + 1}")
            self.page_list.setCurrentRow(0)
            self._set_document_actions_enabled(True)
            self._refresh_detection_table()
            self.status_label.setText(f"PDF aberto: {self.pdf_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao abrir PDF", str(exc))

    def _on_page_changed(self, row: int) -> None:
        if row < 0 or self.document is None:
            return
        self.current_page_index = row
        self._render_current_page()

    def _render_current_page(self) -> None:
        if self.document is None:
            return
        try:
            self.current_render = render_page_png_bytes(
                self.document,
                self.current_page_index,
                dpi=int(self.dpi_input.value()),
            )
            self.viewer.set_page_image(self.current_render.png_bytes)
            self.current_selection = None
            self._refresh_overlays()
            self.status_label.setText(
                f"Pagina {self.current_page_index + 1}/{self.document.page_count} "
                f"renderizada em {self.current_render.width}x{self.current_render.height}."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao renderizar pagina", str(exc))

    def _on_rect_selected(self, rect: QRectF) -> None:
        self.current_selection = (rect.left(), rect.top(), rect.right(), rect.bottom())
        self.status_label.setText(
            "Selecao: "
            f"x={rect.left():.1f}, y={rect.top():.1f}, "
            f"w={rect.width():.1f}, h={rect.height():.1f}"
        )

    def _add_selection(self) -> None:
        if self.document is None or self.current_render is None or self.current_selection is None:
            QMessageBox.information(self, "Selecao necessaria", "Selecione uma area na pagina primeiro.")
            return

        page = self.document.load_page(self.current_page_index)
        geometry = PageGeometry(
            page_width=float(page.rect.width),
            page_height=float(page.rect.height),
            image_width=self.current_render.width,
            image_height=self.current_render.height,
        )
        bbox_pdf = image_rect_to_pdf(self.current_selection, geometry)
        class_name = self.class_combo.currentText() or "manual"
        replacement = self.replacement_input.text()
        if not replacement:
            QMessageBox.information(self, "Texto necessario", "Informe o texto substituto.")
            return

        detection = Detection(
            page_index=self.current_page_index,
            bbox_pdf=bbox_pdf,
            bbox_image=self.current_selection,
            class_name=class_name,
            replacement=replacement,
            confidence=1.0,
            source="manual",
            status="accepted",
        )
        self.detections.append(detection)
        crop_message = ""
        try:
            crop = save_detection_crop(
                self.current_render.png_bytes,
                detection,
                source_pdf=self.pdf_path or "",
                dpi=int(self.dpi_input.value()),
            )
            crop_message = f" Recorte salvo: {crop.image_path}"
        except Exception as exc:
            crop_message = f" Recorte nao salvo: {exc}"
        self._refresh_detection_table()
        self._refresh_overlays()
        self.status_label.setText(f"Substituicao adicionada.{crop_message}")

    def _detect_unicode_text(self) -> None:
        if self.pdf_path is None:
            return
        try:
            detections = detect_unicode_glyphs(self.pdf_path, mapping=self.mapping)
            self.detections.extend(detections)
            self._refresh_detection_table()
            self._refresh_overlays()
            self.status_label.setText(f"{len(detections)} glifos Unicode detectados.")
        except Exception as exc:
            QMessageBox.critical(self, "Erro na deteccao textual", str(exc))

    def _detect_templates(self) -> None:
        if self.pdf_path is None:
            return
        template_dir = QFileDialog.getExistingDirectory(
            self,
            "Selecionar pasta de templates",
            str(Path("data/templates").resolve()),
        )
        if not template_dir:
            return
        try:
            self.status_label.setText("Detectando templates...")
            QApplication.processEvents()
            detections = detect_template_glyphs(
                self.pdf_path,
                template_dir=template_dir,
                mapping=self.mapping,
                dpi=int(self.dpi_input.value()),
                threshold=0.85,
            )
            self.detections.extend(detections)
            self._refresh_detection_table()
            self._refresh_overlays()
            self.status_label.setText(f"{len(detections)} glifos detectados por template.")
        except Exception as exc:
            QMessageBox.critical(self, "Erro na deteccao por template", str(exc))

    def _detect_model(self) -> None:
        if self.pdf_path is None:
            return
        model_path = Path("data/models/glyph_classifier.pt")
        if not model_path.exists():
            QMessageBox.information(
                self,
                "Modelo nao encontrado",
                "Treine o classificador antes de detectar com modelo.",
            )
            return
        try:
            self.status_label.setText("Detectando com modelo...")
            QApplication.processEvents()
            detections = detect_contextual_model_glyphs(
                self.pdf_path,
                model_path=model_path,
                mapping=self.mapping,
                dpi=int(self.dpi_input.value()),
                confidence_threshold=0.8,
                visual_confidence_threshold=0.97,
                min_size=8,
                max_size=140,
                padding=2,
                board_mode="exclude",
            )
            self.detections.extend(detections)
            self._refresh_detection_table()
            self._refresh_overlays()
            self.status_label.setText(f"{len(detections)} glifos detectados pelo modelo.")
        except Exception as exc:
            QMessageBox.critical(self, "Erro na deteccao por modelo", str(exc))

    def _export_pdf(self) -> None:
        if self.pdf_path is None or self.document is None:
            return
        if not self.detections:
            QMessageBox.information(self, "Nada para exportar", "Adicione pelo menos uma substituicao.")
            return
        output, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar PDF",
            str(self.pdf_path.with_name(f"{self.pdf_path.stem}_glifos.pdf")),
            "PDF (*.pdf)",
        )
        if not output:
            return
        try:
            operations = detections_to_operations(
                self.detections,
                mode=self.mode_combo.currentText(),
                font_name="helv",
            )
            apply_replacements(
                self.pdf_path,
                output,
                operations,
                margin=float(self.margin_input.value()),
            )
            report_path = Path(output).with_suffix(".report.json")
            report = {
                "input_pdf": str(self.pdf_path),
                "output_pdf": output,
                "mode": self.mode_combo.currentText(),
                "total_detections": len(self.detections),
                "applied": len(operations),
                "detections": [detection.to_dict() for detection in self.detections],
            }
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            self.status_label.setText(f"PDF exportado: {output}")
            QMessageBox.information(self, "Exportado", f"PDF exportado:\n{output}")
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao exportar", str(exc))

    def _remove_selected_detection(self) -> None:
        selected = self.detection_table.selectionModel().selectedRows()
        if not selected:
            return
        for index in sorted((item.row() for item in selected), reverse=True):
            del self.detections[index]
        self._refresh_detection_table()
        self._refresh_overlays()

    def _on_detection_selected(self) -> None:
        selected = self.detection_table.selectionModel().selectedRows()
        if not selected:
            return
        detection = self.detections[selected[0].row()]
        if detection.page_index != self.current_page_index:
            self.page_list.setCurrentRow(detection.page_index)

    def _refresh_detection_table(self) -> None:
        self.detection_table.setRowCount(len(self.detections))
        for row, detection in enumerate(self.detections):
            values = [
                str(detection.page_index + 1),
                detection.class_name,
                detection.replacement,
                f"{detection.confidence:.3f}",
                detection.source,
                detection.status,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~ITEM_IS_EDITABLE)
                self.detection_table.setItem(row, column, item)

    def _refresh_overlays(self) -> None:
        if self.document is None or self.current_render is None:
            return
        page = self.document.load_page(self.current_page_index)
        geometry = PageGeometry(
            page_width=float(page.rect.width),
            page_height=float(page.rect.height),
            image_width=self.current_render.width,
            image_height=self.current_render.height,
        )
        page_detections = [
            detection for detection in self.detections if detection.page_index == self.current_page_index
        ]
        self.viewer.set_detections(page_detections, geometry)

    def _sync_replacement_from_class(self, class_name: str) -> None:
        replacement = self.mapping.replacement_for_class(class_name)
        if replacement:
            self.replacement_input.setText(replacement)

    def _previous_page(self) -> None:
        if self.document is None:
            return
        self.page_list.setCurrentRow(max(0, self.current_page_index - 1))

    def _next_page(self) -> None:
        if self.document is None:
            return
        self.page_list.setCurrentRow(min(self.document.page_count - 1, self.current_page_index + 1))

    def _zoom_in(self) -> None:
        self.viewer.zoom_in()

    def _zoom_out(self) -> None:
        self.viewer.zoom_out()

    def _zoom_actual(self) -> None:
        self.viewer.reset_zoom()

    def _zoom_fit(self) -> None:
        self.viewer.fit_to_view()

    def _toggle_pdf_focus(self, enabled: bool) -> None:
        if enabled:
            self._normal_splitter_sizes = self.splitter.sizes()
            self.page_list.setVisible(False)
            self.right_tabs.setVisible(False)
            self.splitter.setSizes([0, max(1, sum(self._normal_splitter_sizes)), 0])
            self.focus_pdf_action.setText("Paineis")
            self.status_label.setText(
                "Modo foco PDF ativo. Pressione F11 de novo para mostrar os paineis."
            )
            return

        self.page_list.setVisible(True)
        self.right_tabs.setVisible(True)
        if self._normal_splitter_sizes:
            self.splitter.setSizes(self._normal_splitter_sizes)
        else:
            self.splitter.setSizes([110, 1060, 330])
        self.focus_pdf_action.setText("Foco PDF")
        self.status_label.setText("Paineis restaurados.")

    def _show_inspection(self) -> None:
        if self.pdf_path is None:
            return
        try:
            info = inspect_pdf(self.pdf_path)
            QMessageBox.information(
                self,
                "Inspecao do PDF",
                json.dumps(info, indent=2, ensure_ascii=False)[:6000],
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao inspecionar", str(exc))

    def _open_settings(self) -> None:
        dialog = SettingsDialog(dpi=int(self.dpi_input.value()), parent=self)
        if dialog.exec():
            self.dpi_input.setValue(dialog.dpi())


def run() -> int:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    return exec_app(app)
