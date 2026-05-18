from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import fitz


@dataclass(frozen=True)
class RenderedPage:
    page_index: int
    width: int
    height: int
    dpi: int
    png_bytes: bytes


def render_page_png_bytes(
    document: fitz.Document,
    page_index: int,
    dpi: int = 180,
    clip: Optional[fitz.Rect] = None,
) -> RenderedPage:
    page = document.load_page(page_index)
    scale = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False, clip=clip)
    return RenderedPage(
        page_index=page_index,
        width=pixmap.width,
        height=pixmap.height,
        dpi=dpi,
        png_bytes=pixmap.tobytes("png"),
    )


def render_page_to_file(
    document: fitz.Document,
    page_index: int,
    output_path: Union[str, Path],
    dpi: int = 180,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_page_png_bytes(document, page_index, dpi=dpi)
    output.write_bytes(rendered.png_bytes)
    return output
