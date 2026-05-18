from __future__ import annotations

from typing import Iterable, Optional, Tuple

from app.models import Detection
from app.pdf.coordinates import PageGeometry, pdf_rect_to_image
from app.ui.qt import (
    ANCHOR_UNDER_MOUSE,
    ANCHOR_VIEW_CENTER,
    ARROW_CURSOR,
    CONTROL_MODIFIER,
    DASH_LINE,
    KEEP_ASPECT_RATIO,
    LEFT_BUTTON,
    NO_DRAG,
    PAINTER_ANTIALIASING,
    QColor,
    QBrush,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QPen,
    QPixmap,
    QRectF,
    Signal,
)


class PdfPageView(QGraphicsView):
    rect_selected = Signal(QRectF)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(PAINTER_ANTIALIASING, True)
        self.setDragMode(NO_DRAG)
        self.setCursor(ARROW_CURSOR)
        self.setTransformationAnchor(ANCHOR_UNDER_MOUSE)
        self.setResizeAnchor(ANCHOR_VIEW_CENTER)

        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._selection_item: Optional[QGraphicsRectItem] = None
        self._drag_origin = None
        self._overlay_items = []
        self._image_size: Optional[Tuple[int, int]] = None
        self._zoom_factor = 1.0

    def set_page_image(self, png_bytes: bytes) -> None:
        pixmap = QPixmap()
        pixmap.loadFromData(png_bytes, "PNG")
        self._scene.clear()
        self._overlay_items = []
        self._selection_item = None
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(0, 0, pixmap.width(), pixmap.height()))
        self._image_size = (pixmap.width(), pixmap.height())
        self.resetTransform()
        self._zoom_factor = 1.0

    def zoom_in(self) -> None:
        self.zoom_by(1.2)

    def zoom_out(self) -> None:
        self.zoom_by(1 / 1.2)

    def zoom_by(self, factor: float) -> None:
        if self._pixmap_item is None:
            return
        next_zoom = self._zoom_factor * factor
        if next_zoom < 0.1 or next_zoom > 8.0:
            return
        self.scale(factor, factor)
        self._zoom_factor = next_zoom

    def reset_zoom(self) -> None:
        if self._pixmap_item is None:
            return
        self.resetTransform()
        self._zoom_factor = 1.0

    def fit_to_view(self) -> None:
        if self._pixmap_item is None:
            return
        self.fitInView(self._scene.sceneRect(), KEEP_ASPECT_RATIO)
        self._zoom_factor = float(self.transform().m11())

    def image_size(self) -> Optional[Tuple[int, int]]:
        return self._image_size

    def clear_selection(self) -> None:
        if self._selection_item is not None:
            self._scene.removeItem(self._selection_item)
            self._selection_item = None

    def set_detections(self, detections: Iterable[Detection], geometry: PageGeometry) -> None:
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items = []

        pen = QPen(QColor(20, 120, 220), 2)
        brush = QBrush(QColor(20, 120, 220, 25))
        for detection in detections:
            rect = pdf_rect_to_image(detection.bbox_pdf, geometry)
            x0, y0, x1, y1 = rect
            item = self._scene.addRect(QRectF(x0, y0, x1 - x0, y1 - y0), pen, brush)
            item.setToolTip(
                f"{detection.class_name}: {detection.replacement} ({detection.confidence:.2f})"
            )
            self._overlay_items.append(item)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & CONTROL_MODIFIER:
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.zoom_by(factor)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == LEFT_BUTTON and self._pixmap_item is not None:
            self.setDragMode(NO_DRAG)
            self.setCursor(ARROW_CURSOR)
            self._drag_origin = self.mapToScene(event.pos())
            self.clear_selection()
            pen = QPen(QColor(220, 40, 40), 2, DASH_LINE)
            self._selection_item = self._scene.addRect(QRectF(self._drag_origin, self._drag_origin), pen)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_origin is not None and self._selection_item is not None:
            current = self.mapToScene(event.pos())
            rect = QRectF(self._drag_origin, current).normalized()
            rect = rect.intersected(self._scene.sceneRect())
            self._selection_item.setRect(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == LEFT_BUTTON and self._drag_origin is not None:
            self.setDragMode(NO_DRAG)
            self.setCursor(ARROW_CURSOR)
            rect = self._selection_item.rect() if self._selection_item is not None else QRectF()
            self._drag_origin = None
            if rect.width() >= 2 and rect.height() >= 2:
                self.rect_selected.emit(rect)
            event.accept()
            return
        super().mouseReleaseEvent(event)
