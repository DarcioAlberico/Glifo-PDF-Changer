import io
import json
from pathlib import Path

from PIL import Image

from app.models import Detection
from app.training.dataset import (
    discover_classification_samples,
    save_detection_crop,
    summarize_classification_dataset,
)


def test_save_detection_crop_writes_image_and_annotation(tmp_path):
    image_bytes = _make_png_bytes()
    crops_dir = tmp_path / "crops"
    annotations_path = tmp_path / "annotations" / "crops.json"
    detection = Detection(
        page_index=0,
        bbox_pdf=(10.0, 20.0, 30.0, 40.0),
        bbox_image=(5.0, 6.0, 25.0, 26.0),
        class_name="white_knight",
        replacement="N",
        source="manual",
    )

    annotation = save_detection_crop(
        image_bytes,
        detection,
        source_pdf=tmp_path / "book.pdf",
        dpi=180,
        crops_dir=crops_dir,
        annotations_path=annotations_path,
    )

    assert Path(annotation.image_path).exists()
    assert annotations_path.exists()
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    assert data[0]["class_name"] == "knight"
    assert data[0]["replacement"] == "N"

    samples = discover_classification_samples(crops_dir)
    assert len(samples) == 1
    assert samples[0].class_name == "knight"
    with Image.open(samples[0].image_path) as crop:
        assert crop.size == (20, 20)


def test_summarize_classification_dataset_counts_classes(tmp_path):
    image_bytes = _make_png_bytes()
    crops_dir = tmp_path / "crops"
    annotations_path = tmp_path / "annotations" / "crops.json"
    for class_name in ["white_knight", "white_knight", "black_queen"]:
        detection = Detection(
            page_index=0,
            bbox_pdf=(10.0, 20.0, 30.0, 40.0),
            bbox_image=(5.0, 6.0, 25.0, 26.0),
            class_name=class_name,
            replacement="N",
            source="manual",
        )
        save_detection_crop(
            image_bytes,
            detection,
            source_pdf=tmp_path / "book.pdf",
            dpi=180,
            crops_dir=crops_dir,
            annotations_path=annotations_path,
        )

    summary = summarize_classification_dataset(crops_dir, annotations_path)

    assert summary["total_images"] == 3
    assert summary["total_annotations"] == 3
    assert summary["classes"] == {"knight": 2, "queen": 1}


def _make_png_bytes():
    image = Image.new("RGB", (40, 40), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
