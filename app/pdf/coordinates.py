from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from app.models import ImageRect, PdfRect


@dataclass(frozen=True)
class PageGeometry:
    page_width: float
    page_height: float
    image_width: int
    image_height: int

    @property
    def scale_x(self) -> float:
        return self.page_width / float(self.image_width)

    @property
    def scale_y(self) -> float:
        return self.page_height / float(self.image_height)


def normalize_rect(rect: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x0, y0, x1, y1 = rect
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def image_rect_to_pdf(rect: ImageRect, geometry: PageGeometry) -> PdfRect:
    x0, y0, x1, y1 = normalize_rect(rect)
    return clamp_pdf_rect(
        (
            x0 * geometry.scale_x,
            y0 * geometry.scale_y,
            x1 * geometry.scale_x,
            y1 * geometry.scale_y,
        ),
        geometry.page_width,
        geometry.page_height,
    )


def pdf_rect_to_image(rect: PdfRect, geometry: PageGeometry) -> ImageRect:
    x0, y0, x1, y1 = normalize_rect(rect)
    return (
        x0 / geometry.scale_x,
        y0 / geometry.scale_y,
        x1 / geometry.scale_x,
        y1 / geometry.scale_y,
    )


def expand_pdf_rect(
    rect: PdfRect,
    margin: float,
    page_width: float,
    page_height: float,
) -> PdfRect:
    x0, y0, x1, y1 = normalize_rect(rect)
    return clamp_pdf_rect((x0 - margin, y0 - margin, x1 + margin, y1 + margin), page_width, page_height)


def clamp_pdf_rect(rect: PdfRect, page_width: float, page_height: float) -> PdfRect:
    x0, y0, x1, y1 = normalize_rect(rect)
    return (
        max(0.0, min(float(page_width), x0)),
        max(0.0, min(float(page_height), y0)),
        max(0.0, min(float(page_width), x1)),
        max(0.0, min(float(page_height), y1)),
    )
