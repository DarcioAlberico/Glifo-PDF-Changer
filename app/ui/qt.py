from __future__ import annotations

import contextlib
import io


def _load_qt():
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            from PySide6.QtCore import QRectF, Qt, Signal
            from PySide6.QtGui import QAction, QColor, QBrush, QPainter, QPen, QPixmap
            from PySide6.QtWidgets import (
                QApplication,
                QComboBox,
                QDialog,
                QDialogButtonBox,
                QDoubleSpinBox,
                QFileDialog,
                QFormLayout,
                QGraphicsPixmapItem,
                QGraphicsRectItem,
                QGraphicsScene,
                QGraphicsView,
                QHBoxLayout,
                QHeaderView,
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
            )

        return {
            "api": "PySide6",
            "QRectF": QRectF,
            "Qt": Qt,
            "Signal": Signal,
            "QAction": QAction,
            "QColor": QColor,
            "QBrush": QBrush,
            "QPainter": QPainter,
            "QPen": QPen,
            "QPixmap": QPixmap,
            "QApplication": QApplication,
            "QComboBox": QComboBox,
            "QDialog": QDialog,
            "QDialogButtonBox": QDialogButtonBox,
            "QDoubleSpinBox": QDoubleSpinBox,
            "QFileDialog": QFileDialog,
            "QFormLayout": QFormLayout,
            "QGraphicsPixmapItem": QGraphicsPixmapItem,
            "QGraphicsRectItem": QGraphicsRectItem,
            "QGraphicsScene": QGraphicsScene,
            "QGraphicsView": QGraphicsView,
            "QHBoxLayout": QHBoxLayout,
            "QHeaderView": QHeaderView,
            "QLabel": QLabel,
            "QLineEdit": QLineEdit,
            "QListWidget": QListWidget,
            "QMainWindow": QMainWindow,
            "QMessageBox": QMessageBox,
            "QPushButton": QPushButton,
            "QSpinBox": QSpinBox,
            "QSplitter": QSplitter,
            "QTableWidget": QTableWidget,
            "QTableWidgetItem": QTableWidgetItem,
            "QTabWidget": QTabWidget,
            "QToolBar": QToolBar,
            "QVBoxLayout": QVBoxLayout,
            "QWidget": QWidget,
        }
    except Exception:
        pass

    try:
        from PyQt6.QtCore import QRectF, Qt, pyqtSignal as Signal
        from PyQt6.QtGui import QAction, QColor, QBrush, QPainter, QPen, QPixmap
        from PyQt6.QtWidgets import (
            QApplication,
            QComboBox,
            QDialog,
            QDialogButtonBox,
            QDoubleSpinBox,
            QFileDialog,
            QFormLayout,
            QGraphicsPixmapItem,
            QGraphicsRectItem,
            QGraphicsScene,
            QGraphicsView,
            QHBoxLayout,
            QHeaderView,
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
        )

        return {
            "api": "PyQt6",
            "QRectF": QRectF,
            "Qt": Qt,
            "Signal": Signal,
            "QAction": QAction,
            "QColor": QColor,
            "QBrush": QBrush,
            "QPainter": QPainter,
            "QPen": QPen,
            "QPixmap": QPixmap,
            "QApplication": QApplication,
            "QComboBox": QComboBox,
            "QDialog": QDialog,
            "QDialogButtonBox": QDialogButtonBox,
            "QDoubleSpinBox": QDoubleSpinBox,
            "QFileDialog": QFileDialog,
            "QFormLayout": QFormLayout,
            "QGraphicsPixmapItem": QGraphicsPixmapItem,
            "QGraphicsRectItem": QGraphicsRectItem,
            "QGraphicsScene": QGraphicsScene,
            "QGraphicsView": QGraphicsView,
            "QHBoxLayout": QHBoxLayout,
            "QHeaderView": QHeaderView,
            "QLabel": QLabel,
            "QLineEdit": QLineEdit,
            "QListWidget": QListWidget,
            "QMainWindow": QMainWindow,
            "QMessageBox": QMessageBox,
            "QPushButton": QPushButton,
            "QSpinBox": QSpinBox,
            "QSplitter": QSplitter,
            "QTableWidget": QTableWidget,
            "QTableWidgetItem": QTableWidgetItem,
            "QTabWidget": QTabWidget,
            "QToolBar": QToolBar,
            "QVBoxLayout": QVBoxLayout,
            "QWidget": QWidget,
        }
    except Exception:
        pass

    from PyQt5.QtCore import QRectF, Qt, pyqtSignal as Signal
    from PyQt5.QtGui import QAction, QColor, QBrush, QPainter, QPen, QPixmap
    from PyQt5.QtWidgets import (
        QApplication,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGraphicsPixmapItem,
        QGraphicsRectItem,
        QGraphicsScene,
        QGraphicsView,
        QHBoxLayout,
        QHeaderView,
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
    )

    return {
        "api": "PyQt5",
        "QRectF": QRectF,
        "Qt": Qt,
        "Signal": Signal,
        "QAction": QAction,
        "QColor": QColor,
        "QBrush": QBrush,
        "QPainter": QPainter,
        "QPen": QPen,
        "QPixmap": QPixmap,
        "QApplication": QApplication,
        "QComboBox": QComboBox,
        "QDialog": QDialog,
        "QDialogButtonBox": QDialogButtonBox,
        "QDoubleSpinBox": QDoubleSpinBox,
        "QFileDialog": QFileDialog,
        "QFormLayout": QFormLayout,
        "QGraphicsPixmapItem": QGraphicsPixmapItem,
        "QGraphicsRectItem": QGraphicsRectItem,
        "QGraphicsScene": QGraphicsScene,
        "QGraphicsView": QGraphicsView,
        "QHBoxLayout": QHBoxLayout,
        "QHeaderView": QHeaderView,
        "QLabel": QLabel,
        "QLineEdit": QLineEdit,
        "QListWidget": QListWidget,
        "QMainWindow": QMainWindow,
        "QMessageBox": QMessageBox,
        "QPushButton": QPushButton,
        "QSpinBox": QSpinBox,
        "QSplitter": QSplitter,
        "QTableWidget": QTableWidget,
        "QTableWidgetItem": QTableWidgetItem,
        "QTabWidget": QTabWidget,
        "QToolBar": QToolBar,
        "QVBoxLayout": QVBoxLayout,
        "QWidget": QWidget,
    }


_QT = _load_qt()

QT_API = _QT["api"]
QRectF = _QT["QRectF"]
Qt = _QT["Qt"]
Signal = _QT["Signal"]
QAction = _QT["QAction"]
QColor = _QT["QColor"]
QBrush = _QT["QBrush"]
QPainter = _QT["QPainter"]
QPen = _QT["QPen"]
QPixmap = _QT["QPixmap"]
QApplication = _QT["QApplication"]
QComboBox = _QT["QComboBox"]
QDialog = _QT["QDialog"]
QDialogButtonBox = _QT["QDialogButtonBox"]
QDoubleSpinBox = _QT["QDoubleSpinBox"]
QFileDialog = _QT["QFileDialog"]
QFormLayout = _QT["QFormLayout"]
QGraphicsPixmapItem = _QT["QGraphicsPixmapItem"]
QGraphicsRectItem = _QT["QGraphicsRectItem"]
QGraphicsScene = _QT["QGraphicsScene"]
QGraphicsView = _QT["QGraphicsView"]
QHBoxLayout = _QT["QHBoxLayout"]
QHeaderView = _QT["QHeaderView"]
QLabel = _QT["QLabel"]
QLineEdit = _QT["QLineEdit"]
QListWidget = _QT["QListWidget"]
QMainWindow = _QT["QMainWindow"]
QMessageBox = _QT["QMessageBox"]
QPushButton = _QT["QPushButton"]
QSpinBox = _QT["QSpinBox"]
QSplitter = _QT["QSplitter"]
QTableWidget = _QT["QTableWidget"]
QTableWidgetItem = _QT["QTableWidgetItem"]
QTabWidget = _QT["QTabWidget"]
QToolBar = _QT["QToolBar"]
QVBoxLayout = _QT["QVBoxLayout"]
QWidget = _QT["QWidget"]


def qt_enum(owner, enum_name: str, legacy_name: str):
    enum_owner = getattr(owner, enum_name, None)
    if enum_owner is not None and hasattr(enum_owner, legacy_name):
        return getattr(enum_owner, legacy_name)
    return getattr(owner, legacy_name)


KEEP_ASPECT_RATIO = qt_enum(Qt, "AspectRatioMode", "KeepAspectRatio")
CONTROL_MODIFIER = qt_enum(Qt, "KeyboardModifier", "ControlModifier")
LEFT_BUTTON = qt_enum(Qt, "MouseButton", "LeftButton")
DASH_LINE = qt_enum(Qt, "PenStyle", "DashLine")
ITEM_IS_EDITABLE = qt_enum(Qt, "ItemFlag", "ItemIsEditable")
ARROW_CURSOR = qt_enum(Qt, "CursorShape", "ArrowCursor")

ANCHOR_UNDER_MOUSE = qt_enum(QGraphicsView, "ViewportAnchor", "AnchorUnderMouse")
ANCHOR_VIEW_CENTER = qt_enum(QGraphicsView, "ViewportAnchor", "AnchorViewCenter")
NO_DRAG = qt_enum(QGraphicsView, "DragMode", "NoDrag")
SCROLL_HAND_DRAG = qt_enum(QGraphicsView, "DragMode", "ScrollHandDrag")
HEADER_STRETCH = qt_enum(QHeaderView, "ResizeMode", "Stretch")
PAINTER_ANTIALIASING = qt_enum(QPainter, "RenderHint", "Antialiasing")

DIALOG_OK = qt_enum(QDialogButtonBox, "StandardButton", "Ok")
DIALOG_CANCEL = qt_enum(QDialogButtonBox, "StandardButton", "Cancel")


def exec_app(app) -> int:
    if hasattr(app, "exec"):
        return int(app.exec())
    return int(app.exec_())
