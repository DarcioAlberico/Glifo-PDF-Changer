from __future__ import annotations


class DoctrEngine:
    def __init__(self) -> None:
        try:
            import doctr  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "python-doctr nao esta instalado. Instale com `python -m pip install -e .[ocr]`."
            ) from exc

    def recognize(self, image):
        raise NotImplementedError("OCR com docTR ainda nao foi conectado neste MVP.")
