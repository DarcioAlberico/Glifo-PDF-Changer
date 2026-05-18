from __future__ import annotations

from app.training.dataset import summarize_classification_dataset
from app.training.train_classifier import train_classifier
from app.ui.qt import QApplication, QFormLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget


class TrainingPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)

        self.model_label = QLabel("Modelo: data/models/glyph_classifier.pt")
        self.model_label.setWordWrap(True)

        self.epochs_input = QSpinBox()
        self.epochs_input.setRange(1, 500)
        self.epochs_input.setValue(20)

        self.refresh_button = QPushButton("Atualizar resumo")
        self.refresh_button.clicked.connect(self.refresh_summary)

        self.train_button = QPushButton("Treinar classificador")
        self.train_button.clicked.connect(self.train_model)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Treinamento PyTorch"))
        layout.addWidget(self.summary_label)
        layout.addWidget(self.model_label)
        form = QFormLayout()
        form.addRow("Epocas", self.epochs_input)
        layout.addLayout(form)
        layout.addWidget(self.refresh_button)
        layout.addWidget(self.train_button)
        layout.addStretch()
        self.refresh_summary()

    def refresh_summary(self) -> None:
        try:
            summary = summarize_classification_dataset()
        except Exception as exc:
            self.summary_label.setText(f"Dataset indisponivel: {exc}")
            return

        classes = summary.get("classes", {})
        class_lines = ", ".join(f"{name}: {count}" for name, count in sorted(classes.items()))
        self.summary_label.setText(
            f"Recortes: {summary.get('total_images', 0)} | "
            f"Anotacoes: {summary.get('total_annotations', 0)}\n"
            f"Classes: {class_lines or 'nenhuma'}"
        )

    def train_model(self) -> None:
        self.train_button.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.epochs_input.setEnabled(False)
        self.model_label.setText("Treinando modelo...")
        QApplication.processEvents()
        try:
            result = train_classifier(
                crops_dir="data/crops",
                output_path="data/models/glyph_classifier.pt",
                epochs=int(self.epochs_input.value()),
                batch_size=32,
                image_size=64,
                learning_rate=1e-3,
                val_split=0.2,
                seed=13,
                device_name="auto",
            )
        except ImportError:
            QMessageBox.critical(
                self,
                "PyTorch nao instalado",
                "Rode `uv sync --extra dev --extra ml` antes de treinar.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Erro no treino", str(exc))
        else:
            accuracy = float(result.get("best_val_accuracy", 0.0))
            self.model_label.setText(
                f"Modelo salvo: {result.get('output_path')}\n"
                f"Melhor validacao: {accuracy:.2%}"
            )
            QMessageBox.information(
                self,
                "Treino concluido",
                f"Modelo salvo em:\n{result.get('output_path')}\n\n"
                f"Melhor validacao: {accuracy:.2%}",
            )
            self.refresh_summary()
        finally:
            self.train_button.setEnabled(True)
            self.refresh_button.setEnabled(True)
            self.epochs_input.setEnabled(True)
