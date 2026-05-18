from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from PIL import Image

from app.models import Detection, ImageRect, PdfRect
from app.pdf.coordinates import normalize_rect
from app.replacement.mapping import canonical_piece_class


@dataclass
class CocoDataset:
    images: List[Dict[str, object]] = field(default_factory=list)
    annotations: List[Dict[str, object]] = field(default_factory=list)
    categories: List[Dict[str, object]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str) -> "CocoDataset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            images=list(data.get("images", [])),
            annotations=list(data.get("annotations", [])),
            categories=list(data.get("categories", [])),
        )

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "images": self.images,
                    "annotations": self.annotations,
                    "categories": self.categories,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def add_category(self, name: str) -> int:
        for category in self.categories:
            if category.get("name") == name:
                return int(category["id"])
        category_id = len(self.categories) + 1
        self.categories.append({"id": category_id, "name": name})
        return category_id


@dataclass(frozen=True)
class CropAnnotation:
    image_path: str
    class_name: str
    replacement: str
    source_pdf: str
    page_index: int
    bbox_pdf: PdfRect
    bbox_image: ImageRect
    dpi: int
    source: str = "manual"
    status: str = "accepted"
    created_at: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "image_path": self.image_path,
            "class_name": self.class_name,
            "replacement": self.replacement,
            "source_pdf": self.source_pdf,
            "page_index": self.page_index,
            "bbox_pdf": list(self.bbox_pdf),
            "bbox_image": list(self.bbox_image),
            "dpi": self.dpi,
            "source": self.source,
            "status": self.status,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CropAnnotation":
        return cls(
            image_path=str(data["image_path"]),
            class_name=str(data["class_name"]),
            replacement=str(data.get("replacement", "")),
            source_pdf=str(data.get("source_pdf", "")),
            page_index=int(data.get("page_index", 0)),
            bbox_pdf=_rect_from_json(data.get("bbox_pdf")),
            bbox_image=_rect_from_json(data.get("bbox_image")),
            dpi=int(data.get("dpi", 0)),
            source=str(data.get("source", "manual")),
            status=str(data.get("status", "accepted")),
            created_at=str(data.get("created_at", "")),
        )


@dataclass(frozen=True)
class ClassificationSample:
    image_path: Path
    class_name: str


def save_detection_crop(
    page_png_bytes: bytes,
    detection: Detection,
    source_pdf: Union[str, Path],
    dpi: int,
    crops_dir: Union[str, Path] = "data/crops",
    annotations_path: Union[str, Path] = "data/annotations/crops.json",
) -> CropAnnotation:
    if detection.bbox_image is None:
        raise ValueError("Detection is missing bbox_image; cannot save a crop.")

    image = Image.open(io.BytesIO(page_png_bytes)).convert("RGB")
    crop_box = _crop_box_for_image(detection.bbox_image, image.size)
    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        raise ValueError("Selected crop is empty.")

    source_path = Path(source_pdf)
    canonical_class_name = canonical_piece_class(detection.class_name or "manual")
    class_dir = Path(crops_dir) / _safe_name(canonical_class_name)
    class_dir.mkdir(parents=True, exist_ok=True)

    filename = _crop_filename(source_path, detection, crop_box)
    crop_path = _unique_path(class_dir / filename)
    image.crop(crop_box).save(crop_path)

    annotation = CropAnnotation(
        image_path=str(crop_path),
        class_name=canonical_class_name,
        replacement=detection.replacement,
        source_pdf=str(source_path),
        page_index=detection.page_index,
        bbox_pdf=detection.bbox_pdf,
        bbox_image=detection.bbox_image,
        dpi=dpi,
        source=detection.source,
        status=detection.status,
        created_at=_utc_timestamp_iso(),
    )
    append_crop_annotation(annotation, annotations_path)
    return annotation


def append_crop_annotation(
    annotation: CropAnnotation,
    annotations_path: Union[str, Path] = "data/annotations/crops.json",
) -> None:
    path = Path(annotations_path)
    records = load_crop_annotations(path)
    records.append(annotation)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([record.to_dict() for record in records], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_crop_annotations(
    annotations_path: Union[str, Path] = "data/annotations/crops.json",
) -> List[CropAnnotation]:
    path = Path(annotations_path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Crop annotations JSON must be a list.")
    return [CropAnnotation.from_dict(item) for item in data if isinstance(item, dict)]


def discover_classification_samples(
    crops_dir: Union[str, Path] = "data/crops",
    extensions: Optional[Iterable[str]] = None,
) -> List[ClassificationSample]:
    root = Path(crops_dir)
    if not root.exists():
        return []
    active_extensions = {ext.lower() for ext in (extensions or [".png", ".jpg", ".jpeg", ".webp"])}
    samples: List[ClassificationSample] = []
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        class_name = canonical_piece_class(class_dir.name)
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in active_extensions:
                samples.append(ClassificationSample(image_path=image_path, class_name=class_name))
    return samples


def summarize_classification_dataset(
    crops_dir: Union[str, Path] = "data/crops",
    annotations_path: Union[str, Path] = "data/annotations/crops.json",
) -> Dict[str, object]:
    samples = discover_classification_samples(crops_dir)
    annotations = load_crop_annotations(annotations_path)
    counts: Dict[str, int] = {}
    for sample in samples:
        counts[sample.class_name] = counts.get(sample.class_name, 0) + 1
    return {
        "crops_dir": str(Path(crops_dir)),
        "annotations_path": str(Path(annotations_path)),
        "total_images": len(samples),
        "total_annotations": len(annotations),
        "classes": counts,
    }


def _crop_box_for_image(rect: ImageRect, image_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = normalize_rect(rect)
    width, height = image_size
    return (
        max(0, min(width, int(round(x0)))),
        max(0, min(height, int(round(y0)))),
        max(0, min(width, int(round(x1)))),
        max(0, min(height, int(round(y1)))),
    )


def _crop_filename(
    source_pdf: Path,
    detection: Detection,
    crop_box: Sequence[int],
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = _safe_name(source_pdf.stem or "pdf")
    x0, y0, x1, y1 = crop_box
    return f"{timestamp}_{stem}_p{detection.page_index + 1:04d}_{x0}_{y0}_{x1}_{y1}.png"


def _utc_timestamp_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not generate unique path for {path}")


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("._") or "item"


def _rect_from_json(value: object) -> Tuple[float, float, float, float]:
    if not isinstance(value, Sequence) or len(value) != 4:
        raise ValueError("Expected a rectangle with four values.")
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
