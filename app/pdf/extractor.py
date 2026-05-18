from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import fitz

from app.models import Detection
from app.replacement.mapping import ReplacementMapping, load_mapping


def inspect_pdf(path: Union[str, Path]) -> Dict[str, object]:
    pdf_path = Path(path)
    with fitz.open(pdf_path) as document:
        pages: List[Dict[str, object]] = []
        for index in range(document.page_count):
            page = document.load_page(index)
            text = page.get_text("text")
            fonts = _font_names(page)
            images = page.get_images(full=True)
            pages.append(
                {
                    "index": index,
                    "width": float(page.rect.width),
                    "height": float(page.rect.height),
                    "rotation": int(page.rotation),
                    "has_text": bool(text.strip()),
                    "text_length": len(text),
                    "font_count": len(fonts),
                    "fonts": fonts,
                    "image_count": len(images),
                }
            )
        return {
            "path": str(pdf_path),
            "page_count": document.page_count,
            "metadata": dict(document.metadata or {}),
            "pages": pages,
        }


def detect_unicode_glyphs(
    path: Union[str, Path],
    mapping: Optional[ReplacementMapping] = None,
    min_box_size: float = 1.0,
) -> List[Detection]:
    active_mapping = mapping or load_mapping()
    detections: List[Detection] = []
    with fitz.open(path) as document:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            raw = page.get_text("rawdict")
            for block in raw.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        for char in span.get("chars", []):
                            glyph = char.get("c", "")
                            class_name = active_mapping.class_for_glyph(glyph)
                            if class_name is None:
                                continue
                            bbox = tuple(float(value) for value in char.get("bbox", (0, 0, 0, 0)))
                            if len(bbox) != 4:
                                continue
                            if (bbox[2] - bbox[0]) < min_box_size or (bbox[3] - bbox[1]) < min_box_size:
                                continue
                            detections.append(
                                Detection(
                                    page_index=page_index,
                                    bbox_pdf=bbox,  # type: ignore[arg-type]
                                    class_name=class_name,
                                    replacement=active_mapping.replacement_for_class(class_name),
                                    confidence=1.0,
                                    source="unicode_text",
                                    status="accepted",
                                )
                            )
    return detections


def _font_names(page: fitz.Page) -> List[str]:
    names = set()
    for font in page.get_fonts(full=True):
        if len(font) >= 4 and font[3]:
            names.add(str(font[3]))
    return sorted(names)
