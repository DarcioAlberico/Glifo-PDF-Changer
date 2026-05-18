import json

import fitz
from PIL import Image

from app.cli import main
from app.vision.inference import detect_template_glyphs


def test_detect_template_glyphs_finds_rendered_template(tmp_path):
    input_pdf, template_dir = _make_template_fixture(tmp_path)

    detections = detect_template_glyphs(input_pdf, template_dir, dpi=72, threshold=0.99)

    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_name == "knight"
    assert detection.replacement == "N"
    assert detection.source == "template_matching"
    assert detection.bbox_pdf == (35.0, 25.0, 60.0, 50.0)


def test_cli_detect_template_outputs_detections(tmp_path, capsys):
    input_pdf, template_dir = _make_template_fixture(tmp_path)

    exit_code = main(
        [
            "detect-template",
            str(input_pdf),
            "--templates",
            str(template_dir),
            "--dpi",
            "72",
            "--threshold",
            "0.99",
        ]
    )
    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 0
    assert payload[0]["class_name"] == "knight"
    assert payload[0]["replacement"] == "N"


def _make_template_fixture(tmp_path):
    input_pdf = tmp_path / "input.pdf"
    template_dir = tmp_path / "templates"
    template_dir.mkdir()

    document = fitz.open()
    page = document.new_page(width=100, height=100)
    page.draw_rect(fitz.Rect(40, 30, 55, 45), color=(0, 0, 0), fill=(0, 0, 0))
    document.save(str(input_pdf))
    document.close()

    with fitz.open(input_pdf) as rendered_document:
        page = rendered_document.load_page(0)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        image.crop((35, 25, 60, 50)).save(template_dir / "white_knight.png")

    return input_pdf, template_dir
