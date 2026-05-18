from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Iterable, List, Union

import fitz

from app.models import ReplacementOperation
from app.pdf.coordinates import expand_pdf_rect


def apply_replacements(
    input_pdf: Union[str, Path],
    output_pdf: Union[str, Path],
    operations: Iterable[ReplacementOperation],
    margin: float = 0.5,
) -> Path:
    input_path = Path(input_pdf)
    output_path = Path(output_pdf)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    operations_by_page: DefaultDict[int, List[ReplacementOperation]] = defaultdict(list)
    for operation in operations:
        if not operation.replacement_text:
            continue
        operations_by_page[int(operation.page_index)].append(operation)

    with fitz.open(input_path) as document:
        for page_index, page_operations in operations_by_page.items():
            if page_index < 0 or page_index >= document.page_count:
                raise IndexError(f"Page index out of range: {page_index}")
            page = document.load_page(page_index)
            redaction_operations = [op for op in page_operations if op.mode == "redaction"]
            for operation in redaction_operations:
                rect = _fitz_rect_for_operation(page, operation, margin)
                page.add_redact_annot(rect, fill=operation.fill_color)
            if redaction_operations:
                page.apply_redactions()

            for operation in page_operations:
                rect = _fitz_rect_for_operation(page, operation, margin if operation.mode == "overlay" else 0.0)
                _insert_text_to_fit(page, rect, operation)

        document.save(str(output_path), garbage=4, deflate=True)

    return output_path


def _fitz_rect_for_operation(
    page: fitz.Page,
    operation: ReplacementOperation,
    margin: float,
) -> fitz.Rect:
    x0, y0, x1, y1 = expand_pdf_rect(
        operation.bbox_pdf,
        margin=margin,
        page_width=float(page.rect.width),
        page_height=float(page.rect.height),
    )
    return fitz.Rect(x0, y0, x1, y1)


def _insert_text_to_fit(
    page: fitz.Page,
    rect: fitz.Rect,
    operation: ReplacementOperation,
) -> None:
    font_size = operation.font_size or _estimate_font_size(rect, operation.replacement_text)
    min_font_size = 3.0
    while font_size >= min_font_size:
        unused = page.insert_textbox(
            rect,
            operation.replacement_text,
            fontname=operation.font_name,
            fontsize=font_size,
            color=operation.text_color,
            align=fitz.TEXT_ALIGN_CENTER,
        )
        if unused >= 0:
            return
        font_size -= 0.5

    page.insert_text(
        fitz.Point(rect.x0, rect.y1),
        operation.replacement_text,
        fontname=operation.font_name,
        fontsize=max(min_font_size, font_size),
        color=operation.text_color,
    )


def _estimate_font_size(rect: fitz.Rect, text: str) -> float:
    text_length = max(1, len(text))
    by_height = rect.height * 0.72
    by_width = rect.width / (0.62 * text_length)
    return max(3.0, min(by_height, by_width))
