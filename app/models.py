from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


PdfRect = Tuple[float, float, float, float]
ImageRect = Tuple[float, float, float, float]
RgbColor = Tuple[float, float, float]


def rect_from_sequence(values: Sequence[float]) -> PdfRect:
    if len(values) != 4:
        raise ValueError("A rectangle must have exactly four numeric values.")
    x0, y0, x1, y1 = (float(value) for value in values)
    return (x0, y0, x1, y1)


@dataclass
class Detection:
    page_index: int
    bbox_pdf: PdfRect
    class_name: str
    replacement: str
    confidence: float = 1.0
    source: str = "manual"
    status: str = "accepted"
    bbox_image: Optional[ImageRect] = None

    def to_dict(self) -> Dict[str, object]:
        data: Dict[str, object] = {
            "page_index": self.page_index,
            "bbox_pdf": list(self.bbox_pdf),
            "class_name": self.class_name,
            "replacement": self.replacement,
            "confidence": self.confidence,
            "source": self.source,
            "status": self.status,
        }
        if self.bbox_image is not None:
            data["bbox_image"] = list(self.bbox_image)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Detection":
        bbox_pdf_raw = data.get("bbox_pdf")
        if not isinstance(bbox_pdf_raw, Sequence):
            raise ValueError("Detection is missing bbox_pdf.")
        bbox_image_raw = data.get("bbox_image")
        bbox_image = None
        if isinstance(bbox_image_raw, Sequence):
            bbox_image = rect_from_sequence(bbox_image_raw)
        return cls(
            page_index=int(data["page_index"]),
            bbox_pdf=rect_from_sequence(bbox_pdf_raw),
            class_name=str(data.get("class_name", "unknown")),
            replacement=str(data.get("replacement", "")),
            confidence=float(data.get("confidence", 1.0)),
            source=str(data.get("source", "manual")),
            status=str(data.get("status", "accepted")),
            bbox_image=bbox_image,
        )


@dataclass
class ReplacementOperation:
    page_index: int
    bbox_pdf: PdfRect
    replacement_text: str
    class_name: str = "manual"
    mode: str = "redaction"
    confidence: float = 1.0
    source: str = "manual"
    font_name: str = "helv"
    font_size: Optional[float] = None
    text_color: RgbColor = (0.0, 0.0, 0.0)
    fill_color: RgbColor = (1.0, 1.0, 1.0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "page_index": self.page_index,
            "bbox_pdf": list(self.bbox_pdf),
            "replacement_text": self.replacement_text,
            "class_name": self.class_name,
            "mode": self.mode,
            "confidence": self.confidence,
            "source": self.source,
            "font_name": self.font_name,
            "font_size": self.font_size,
            "text_color": list(self.text_color),
            "fill_color": list(self.fill_color),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ReplacementOperation":
        bbox_raw = data.get("bbox_pdf")
        if not isinstance(bbox_raw, Sequence):
            raise ValueError("Replacement operation is missing bbox_pdf.")
        font_size = data.get("font_size")
        return cls(
            page_index=int(data["page_index"]),
            bbox_pdf=rect_from_sequence(bbox_raw),
            replacement_text=str(data.get("replacement_text", data.get("replacement", ""))),
            class_name=str(data.get("class_name", "manual")),
            mode=str(data.get("mode", "redaction")),
            confidence=float(data.get("confidence", 1.0)),
            source=str(data.get("source", "manual")),
            font_name=str(data.get("font_name", "helv")),
            font_size=float(font_size) if font_size is not None else None,
            text_color=_color_from_data(data.get("text_color"), (0.0, 0.0, 0.0)),
            fill_color=_color_from_data(data.get("fill_color"), (1.0, 1.0, 1.0)),
        )

    @classmethod
    def from_detection(
        cls,
        detection: Detection,
        mode: str = "redaction",
        font_name: str = "helv",
        font_size: Optional[float] = None,
    ) -> "ReplacementOperation":
        return cls(
            page_index=detection.page_index,
            bbox_pdf=detection.bbox_pdf,
            replacement_text=detection.replacement,
            class_name=detection.class_name,
            mode=mode,
            confidence=detection.confidence,
            source=detection.source,
            font_name=font_name,
            font_size=font_size,
        )


def detections_to_operations(
    detections: Iterable[Detection],
    mode: str = "redaction",
    font_name: str = "helv",
    font_size: Optional[float] = None,
) -> List[ReplacementOperation]:
    return [
        ReplacementOperation.from_detection(
            detection,
            mode=mode,
            font_name=font_name,
            font_size=font_size,
        )
        for detection in detections
        if detection.status != "rejected"
    ]


def _color_from_data(value: object, fallback: RgbColor) -> RgbColor:
    if not isinstance(value, Sequence) or len(value) != 3:
        return fallback
    return (float(value[0]), float(value[1]), float(value[2]))
