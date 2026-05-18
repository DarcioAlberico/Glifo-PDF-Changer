from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import fitz

from app.pdf.renderer import RenderedPage, render_page_png_bytes


class PdfDocument:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._document = fitz.open(self.path)

    def close(self) -> None:
        self._document.close()

    def __enter__(self) -> "PdfDocument":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    @property
    def fitz_document(self) -> fitz.Document:
        return self._document

    @property
    def page_count(self) -> int:
        return self._document.page_count

    def page_size(self, page_index: int) -> Tuple[float, float]:
        page = self._document.load_page(page_index)
        return (float(page.rect.width), float(page.rect.height))

    def render_page(self, page_index: int, dpi: int = 180) -> RenderedPage:
        return render_page_png_bytes(self._document, page_index, dpi=dpi)
