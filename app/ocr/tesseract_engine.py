from __future__ import annotations


def image_to_text(image, lang: str = "eng") -> str:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract nao esta instalado. Instale com `python -m pip install -e .[ocr]`."
        ) from exc
    return str(pytesseract.image_to_string(image, lang=lang))
