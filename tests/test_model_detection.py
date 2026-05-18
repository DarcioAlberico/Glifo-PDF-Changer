import json

import fitz

from app.cli import main
from app.models import Detection
from app.vision.inference import (
    _ImageCandidate,
    _dedupe_detections,
    detect_contextual_visual_model_glyphs,
    detect_model_glyphs,
    detect_text_model_glyphs,
)


def test_detect_model_glyphs_classifies_text_candidates_outside_boards(tmp_path, monkeypatch):
    input_pdf = _make_model_fixture(tmp_path)
    monkeypatch.setattr("app.vision.inference.GlyphClassifier", _FakeGlyphClassifier)

    detections = detect_model_glyphs(
        input_pdf,
        model_path=tmp_path / "model.pt",
        dpi=72,
        confidence_threshold=0.75,
        min_size=4,
        max_size=40,
        padding=0,
        device_name="cpu",
    )

    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_name == "knight"
    assert detection.replacement == "N"
    assert detection.source == "model_classifier"
    assert detection.confidence == 0.91


def test_detect_model_glyphs_excludes_board_candidates_by_default(tmp_path, monkeypatch):
    input_pdf = _make_board_fixture(tmp_path)
    monkeypatch.setattr("app.vision.inference.GlyphClassifier", _FakeGlyphClassifier)

    detections = detect_model_glyphs(
        input_pdf,
        model_path=tmp_path / "model.pt",
        dpi=144,
        confidence_threshold=0.75,
        min_size=4,
        max_size=80,
        padding=0,
        device_name="cpu",
    )

    assert detections == []


def test_detect_model_glyphs_can_include_board_candidates(tmp_path, monkeypatch):
    input_pdf = _make_board_fixture(tmp_path)
    monkeypatch.setattr("app.vision.inference.GlyphClassifier", _FakeGlyphClassifier)

    detections = detect_model_glyphs(
        input_pdf,
        model_path=tmp_path / "model.pt",
        dpi=144,
        confidence_threshold=0.75,
        min_size=4,
        max_size=80,
        padding=0,
        device_name="cpu",
        board_mode="include",
    )

    assert detections
    assert {detection.class_name for detection in detections} == {"knight"}


def test_cli_detect_model_outputs_detections(tmp_path, monkeypatch, capsys):
    input_pdf = _make_model_fixture(tmp_path)
    monkeypatch.setattr("app.vision.inference.GlyphClassifier", _FakeGlyphClassifier)

    exit_code = main(
        [
            "detect-model",
            str(input_pdf),
            "--model",
            str(tmp_path / "model.pt"),
            "--dpi",
            "72",
            "--confidence",
            "0.75",
            "--min-size",
            "4",
            "--max-size",
            "40",
            "--padding",
            "0",
            "--device",
            "cpu",
            "--candidate-mode",
            "image",
        ]
    )
    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 0
    assert payload[0]["class_name"] == "knight"
    assert payload[0]["replacement"] == "N"


def test_detect_text_model_glyphs_uses_classifier_when_text_rule_is_missing(
    tmp_path, monkeypatch
):
    input_pdf = _make_blank_fixture(tmp_path)
    rules_path = tmp_path / "rules.json"
    rules_path.write_text("[]", encoding="utf-8")
    monkeypatch.setattr("app.vision.inference.GlyphClassifier", _FakeGlyphClassifier)
    monkeypatch.setattr(
        "app.vision.inference._iter_page_chars",
        lambda _page: iter(
            [
                {
                    "c": "Z",
                    "font": "UnknownChessFont",
                    "token_text": "Zf3",
                    "token_offset": 0,
                    "bbox": (10.0, 10.0, 25.0, 25.0),
                }
            ]
        ),
    )

    detections = detect_text_model_glyphs(
        input_pdf,
        model_path=tmp_path / "model.pt",
        dpi=72,
        confidence_threshold=0.75,
        padding=0,
        device_name="cpu",
        rules_path=rules_path,
    )

    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_name == "knight"
    assert detection.replacement == "N"
    assert detection.source == "text_model_fallback"
    assert detection.confidence == 0.91


def test_dedupe_detections_keeps_same_position_on_different_pages():
    detections = [
        Detection(
            page_index=0,
            bbox_pdf=(10.0, 10.0, 20.0, 20.0),
            bbox_image=(10.0, 10.0, 20.0, 20.0),
            class_name="rook",
            replacement="R",
            confidence=0.9,
        ),
        Detection(
            page_index=1,
            bbox_pdf=(10.0, 10.0, 20.0, 20.0),
            bbox_image=(10.0, 10.0, 20.0, 20.0),
            class_name="rook",
            replacement="R",
            confidence=0.9,
        ),
    ]

    assert len(_dedupe_detections(detections, overlap_threshold=0.1)) == 2


def test_contextual_visual_model_only_classifies_candidates_inside_chess_tokens(
    tmp_path, monkeypatch
):
    input_pdf = _make_blank_fixture(tmp_path)
    monkeypatch.setattr("app.vision.inference.GlyphClassifier", _FakeGlyphClassifier)
    monkeypatch.setattr(
        "app.vision.inference._chess_token_regions",
        lambda _page, _geometry, padding: [(10.0, 10.0, 30.0, 30.0)],
    )
    monkeypatch.setattr(
        "app.vision.inference._find_glyph_candidates",
        lambda image, min_size, max_size, padding: [
            _ImageCandidate(bbox_image=(12.0, 12.0, 22.0, 22.0), score=1.0),
            _ImageCandidate(bbox_image=(60.0, 60.0, 70.0, 70.0), score=1.0),
        ],
    )

    detections = detect_contextual_visual_model_glyphs(
        input_pdf,
        model_path=tmp_path / "model.pt",
        dpi=72,
        confidence_threshold=0.75,
        padding=0,
        device_name="cpu",
    )

    assert len(detections) == 1
    assert detections[0].bbox_image == (12.0, 12.0, 22.0, 22.0)
    assert detections[0].source == "contextual_visual_model"


class _FakeGlyphClassifier:
    def __init__(self, model_path, device_name="auto"):
        self.model_path = model_path
        self.device_name = device_name
        self.class_names = ["background", "knight"]

    def classify_crop(self, image):
        return {
            "class_name": "knight",
            "confidence": 0.91,
            "scores": {"knight": 0.91},
        }


def _make_model_fixture(tmp_path):
    input_pdf = tmp_path / "input.pdf"
    document = fitz.open()
    page = document.new_page(width=100, height=100)
    page.draw_oval(fitz.Rect(40, 30, 55, 45), color=(0, 0, 0), fill=(0, 0, 0))
    document.save(str(input_pdf))
    document.close()
    return input_pdf


def _make_board_fixture(tmp_path):
    input_pdf = tmp_path / "board.pdf"
    document = fitz.open()
    page = document.new_page(width=160, height=160)
    for index in range(9):
        offset = 20 + index * 10
        page.draw_line((20, offset), (100, offset), color=(0, 0, 0), width=1)
        page.draw_line((offset, 20), (offset, 100), color=(0, 0, 0), width=1)
    page.draw_oval(fitz.Rect(52, 42, 68, 58), color=(0, 0, 0), fill=(0, 0, 0))
    document.save(str(input_pdf))
    document.close()
    return input_pdf


def _make_blank_fixture(tmp_path):
    input_pdf = tmp_path / "blank.pdf"
    document = fitz.open()
    document.new_page(width=100, height=100)
    document.save(str(input_pdf))
    document.close()
    return input_pdf
