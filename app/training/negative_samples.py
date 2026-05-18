from __future__ import annotations

import json
import io
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import fitz
from PIL import Image

from app.models import PdfRect
from app.pdf.coordinates import PageGeometry, normalize_rect, pdf_rect_to_image
from app.pdf.renderer import render_page_png_bytes
from app.training.dataset import CropAnnotation, load_crop_annotations


NEGATIVE_CLASS_NAME = "background"


def mine_negative_text_crops(
    annotations_path: Union[str, Path] = "data/annotations/crops.json",
    output_dir: Union[str, Path] = "data/crops/background",
    max_samples: int = 1200,
    dpi: int = 300,
    padding: int = 2,
) -> Dict[str, object]:
    annotations = load_crop_annotations(annotations_path)
    positives_by_page = _positives_by_page(annotations)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    written = 0
    considered = 0
    for source_pdf, page_index in sorted(positives_by_page):
        if written >= max_samples:
            break
        pdf_path = _resolve_pdf_path(source_pdf)
        if pdf_path is None:
            continue
        with fitz.open(pdf_path) as document:
            if page_index < 0 or page_index >= document.page_count:
                continue
            page = document.load_page(page_index)
            rendered = render_page_png_bytes(document, page_index, dpi=dpi)
            image = Image.open(io.BytesIO(rendered.png_bytes)).convert("RGB")
            geometry = PageGeometry(
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                image_width=rendered.width,
                image_height=rendered.height,
            )
            positive_rects = positives_by_page[(source_pdf, page_index)]
            for char_index, char in enumerate(_iter_text_chars(page)):
                if written >= max_samples:
                    break
                text = str(char.get("c", ""))
                if not text.strip():
                    continue
                bbox = _rect_from_sequence(char.get("bbox"))
                if bbox is None or _overlaps_any(bbox, positive_rects):
                    continue
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                if width < 2.0 or height < 4.0:
                    continue
                considered += 1
                crop_box = _padded_image_box(pdf_rect_to_image(bbox, geometry), image.size, padding)
                if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                    continue
                filename = f"{_safe_stem(pdf_path.stem)}_p{page_index + 1:04d}_{char_index:05d}.png"
                target = _unique_path(output / filename)
                image.crop(crop_box).save(target)
                written += 1

    return {
        "annotations_path": str(Path(annotations_path)),
        "output_dir": str(output),
        "considered": considered,
        "written": written,
        "class_name": NEGATIVE_CLASS_NAME,
    }


def _positives_by_page(
    annotations: Iterable[CropAnnotation],
) -> Dict[Tuple[str, int], List[PdfRect]]:
    grouped: Dict[Tuple[str, int], List[PdfRect]] = {}
    for annotation in annotations:
        key = (annotation.source_pdf, annotation.page_index)
        grouped.setdefault(key, []).append(annotation.bbox_pdf)
    return grouped


def _iter_text_chars(page: fitz.Page):
    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for char in span.get("chars", []):
                    yield char


def _resolve_pdf_path(source_pdf: str) -> Path | None:
    path = Path(source_pdf)
    if path.exists():
        return path
    candidate = Path("PDF") / path.name
    if candidate.exists():
        return candidate
    return None


def _rect_from_sequence(value: object) -> PdfRect | None:
    if not isinstance(value, Sequence) or len(value) != 4:
        return None
    return normalize_rect((float(value[0]), float(value[1]), float(value[2]), float(value[3])))


def _overlaps_any(rect: PdfRect, others: Sequence[PdfRect]) -> bool:
    return any(_intersection_ratio(rect, other) > 0.05 for other in others)


def _intersection_ratio(rect: PdfRect, other: PdfRect) -> float:
    x0 = max(rect[0], other[0])
    y0 = max(rect[1], other[1])
    x1 = min(rect[2], other[2])
    y1 = min(rect[3], other[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    rect_area = max(1.0, (rect[2] - rect[0]) * (rect[3] - rect[1]))
    return intersection / rect_area


def _padded_image_box(
    rect: Tuple[float, float, float, float],
    image_size: Tuple[int, int],
    padding: int,
) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = normalize_rect(rect)
    width, height = image_size
    return (
        max(0, min(width, int(round(x0)) - padding)),
        max(0, min(height, int(round(y0)) - padding)),
        max(0, min(width, int(round(x1)) + padding)),
        max(0, min(height, int(round(y1)) + padding)),
    )


def _safe_stem(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)[:80]


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not generate unique path for {path}")


def main(argv: Iterable[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="mine-negative-text-crops")
    parser.add_argument("--annotations", default="data/annotations/crops.json")
    parser.add_argument("--output-dir", default="data/crops/background")
    parser.add_argument("--max-samples", type=int, default=1200)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--padding", type=int, default=2)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = mine_negative_text_crops(
        annotations_path=args.annotations,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        dpi=args.dpi,
        padding=args.padding,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
