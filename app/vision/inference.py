from __future__ import annotations

import re
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import fitz
import numpy as np
from PIL import Image

from app.models import Detection, PdfRect
from app.pdf.coordinates import PageGeometry, image_rect_to_pdf
from app.pdf.coordinates import pdf_rect_to_image
from app.pdf.extractor import detect_unicode_glyphs
from app.replacement.mapping import ReplacementMapping, load_mapping
from app.vision.classifier import GlyphClassifier
from app.vision.postprocess import non_max_suppression
from app.vision.template_matching import find_template_matches
from app.vision.text_glyph_map import load_text_glyph_rules


TEMPLATE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
NEGATIVE_CLASS_NAMES = {"background", "negative", "not_piece", "none"}


@dataclass(frozen=True)
class LoadedTemplate:
    class_name: str
    path: Path
    image: np.ndarray


@dataclass(frozen=True)
class _TemplateCandidate:
    page_index: int
    bbox_image: Tuple[float, float, float, float]
    bbox_pdf: Tuple[float, float, float, float]
    class_name: str
    replacement: str
    confidence: float


@dataclass(frozen=True)
class _ImageCandidate:
    bbox_image: Tuple[float, float, float, float]
    score: float


def detect_textual_glyphs(
    pdf_path: str,
    mapping: Optional[ReplacementMapping] = None,
) -> List[Detection]:
    return detect_unicode_glyphs(Path(pdf_path), mapping=mapping)


def detect_model_glyphs(
    pdf_path: Union[str, Path],
    model_path: Union[str, Path],
    mapping: Optional[ReplacementMapping] = None,
    dpi: int = 300,
    pages: Optional[Sequence[int]] = None,
    confidence_threshold: float = 0.95,
    min_size: int = 16,
    max_size: int = 140,
    padding: int = 4,
    overlap_threshold: float = 0.35,
    device_name: str = "auto",
    board_mode: Literal["exclude", "include", "all"] = "exclude",
) -> List[Detection]:
    active_mapping = mapping or load_mapping()
    classifier = GlyphClassifier(model_path, device_name=device_name)
    detections: List[Detection] = []

    with fitz.open(pdf_path) as document:
        page_indexes = list(pages) if pages is not None else list(range(document.page_count))
        for page_index in page_indexes:
            if page_index < 0 or page_index >= document.page_count:
                raise IndexError(f"Pagina fora do intervalo: {page_index}")
            page = document.load_page(page_index)
            image, image_width, image_height = _render_page_gray(page, dpi=dpi)
            geometry = PageGeometry(
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                image_width=image_width,
                image_height=image_height,
            )
            candidates = _find_glyph_candidates(
                image,
                min_size=min_size,
                max_size=max_size,
                padding=padding,
            )
            candidates = _filter_candidates_by_board_mode(
                candidates,
                _find_board_regions(image, max_piece_size=max_size),
                board_mode=board_mode,
            )
            page_detections = _classify_candidates(
                page_index=page_index,
                image=image,
                geometry=geometry,
                candidates=candidates,
                classifier=classifier,
                mapping=active_mapping,
                confidence_threshold=confidence_threshold,
            )
            detections.extend(
                _dedupe_detections(page_detections, overlap_threshold=overlap_threshold)
            )
    return detections


def detect_text_model_glyphs(
    pdf_path: Union[str, Path],
    model_path: Union[str, Path],
    mapping: Optional[ReplacementMapping] = None,
    dpi: int = 300,
    pages: Optional[Sequence[int]] = None,
    confidence_threshold: float = 0.8,
    padding: int = 2,
    board_mode: Literal["exclude", "include", "all"] = "exclude",
    device_name: str = "auto",
    rules_path: Union[str, Path] = "data/models/text_glyph_rules.json",
    validate_with_model: bool = True,
) -> List[Detection]:
    active_mapping = mapping or load_mapping()
    classifier = GlyphClassifier(model_path, device_name=device_name) if validate_with_model else None
    if classifier is not None and not any(
        class_name in NEGATIVE_CLASS_NAMES for class_name in classifier.class_names
    ):
        raise ValueError(
            "O modelo nao tem classe negativa/background. "
            "Rode `uv run glifo-pdf-cli mine-negatives` e treine novamente."
        )
    rules_by_key = load_text_glyph_rules(rules_path)

    detections: List[Detection] = []
    with fitz.open(pdf_path) as document:
        page_indexes = list(pages) if pages is not None else list(range(document.page_count))
        for page_index in page_indexes:
            if page_index < 0 or page_index >= document.page_count:
                raise IndexError(f"Pagina fora do intervalo: {page_index}")
            page = document.load_page(page_index)
            image, image_width, image_height = _render_page_gray(page, dpi=dpi)
            geometry = PageGeometry(
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                image_width=image_width,
                image_height=image_height,
            )
            board_regions = _find_board_regions(image, max_piece_size=140)
            for char in _iter_page_chars(page):
                glyph = str(char.get("c", ""))
                if not glyph.strip():
                    continue
                if glyph.strip() in {".", ",", "'", '"', "`", "’", "‘", "“", "”", "-", "–", "—"}:
                    continue
                token_text = str(char.get("token_text", ""))
                token_offset = int(char.get("token_offset", -1))
                if not _looks_like_chess_notation(token_text):
                    continue
                if _looks_like_coordinate_letter(glyph, token_text, token_offset):
                    continue
                bbox_pdf = _pdf_rect_from_char(char)
                if bbox_pdf is None:
                    continue
                bbox_image = pdf_rect_to_image(bbox_pdf, geometry)
                candidate = _ImageCandidate(bbox_image=bbox_image, score=1.0)
                if not _filter_candidates_by_board_mode([candidate], board_regions, board_mode):
                    continue
                padded_bbox_image = _pad_image_rect(bbox_image, image_width, image_height, padding)
                crop = _crop_candidate(image, padded_bbox_image)
                if crop is None:
                    continue
                rule = rules_by_key.get((str(char.get("font", "")), glyph))
                class_name = ""
                confidence = 0.0
                source = "text_model_classifier"
                if rule is not None and float(rule.confidence) >= confidence_threshold:
                    class_name = active_mapping.canonical_class(rule.class_name)
                    confidence = float(rule.confidence)
                if classifier is not None:
                    result = classifier.classify_crop(crop)
                    model_class_name = active_mapping.canonical_class(str(result["class_name"]))
                    model_confidence = float(result["confidence"])
                    if model_class_name in NEGATIVE_CLASS_NAMES and model_confidence >= 0.9:
                        continue
                    if model_class_name not in NEGATIVE_CLASS_NAMES:
                        if not class_name:
                            class_name = model_class_name
                            source = "text_model_fallback"
                        confidence = min(max(model_confidence, confidence), 1.0)
                if not class_name or confidence < confidence_threshold:
                    continue
                replacement = active_mapping.replacement_for_class(class_name)
                if not replacement:
                    continue
                detections.append(
                    Detection(
                        page_index=page_index,
                        bbox_pdf=bbox_pdf,
                        bbox_image=bbox_image,
                        class_name=class_name,
                        replacement=replacement,
                        confidence=confidence,
                        source=source,
                        status="accepted",
                    )
                )
    return _dedupe_detections(detections, overlap_threshold=0.1)


def detect_contextual_model_glyphs(
    pdf_path: Union[str, Path],
    model_path: Union[str, Path],
    mapping: Optional[ReplacementMapping] = None,
    dpi: int = 300,
    pages: Optional[Sequence[int]] = None,
    confidence_threshold: float = 0.8,
    visual_confidence_threshold: float = 0.97,
    min_size: int = 8,
    max_size: int = 140,
    padding: int = 2,
    overlap_threshold: float = 0.1,
    device_name: str = "auto",
    board_mode: Literal["exclude", "include", "all"] = "exclude",
    rules_path: Union[str, Path] = "data/models/text_glyph_rules.json",
) -> List[Detection]:
    text_detections = detect_text_model_glyphs(
        pdf_path,
        model_path=model_path,
        mapping=mapping,
        dpi=dpi,
        pages=pages,
        confidence_threshold=confidence_threshold,
        padding=padding,
        board_mode=board_mode,
        device_name=device_name,
        rules_path=rules_path,
        validate_with_model=True,
    )
    visual_detections = detect_contextual_visual_model_glyphs(
        pdf_path,
        model_path=model_path,
        mapping=mapping,
        dpi=dpi,
        pages=pages,
        confidence_threshold=visual_confidence_threshold,
        min_size=min_size,
        max_size=max_size,
        padding=padding,
        overlap_threshold=overlap_threshold,
        device_name=device_name,
        board_mode=board_mode,
    )
    return _dedupe_detections(
        [*text_detections, *visual_detections],
        overlap_threshold=overlap_threshold,
    )


def detect_contextual_visual_model_glyphs(
    pdf_path: Union[str, Path],
    model_path: Union[str, Path],
    mapping: Optional[ReplacementMapping] = None,
    dpi: int = 300,
    pages: Optional[Sequence[int]] = None,
    confidence_threshold: float = 0.97,
    min_size: int = 8,
    max_size: int = 140,
    padding: int = 2,
    overlap_threshold: float = 0.1,
    device_name: str = "auto",
    board_mode: Literal["exclude", "include", "all"] = "exclude",
) -> List[Detection]:
    active_mapping = mapping or load_mapping()
    classifier = GlyphClassifier(model_path, device_name=device_name)
    detections: List[Detection] = []

    with fitz.open(pdf_path) as document:
        page_indexes = list(pages) if pages is not None else list(range(document.page_count))
        for page_index in page_indexes:
            if page_index < 0 or page_index >= document.page_count:
                raise IndexError(f"Pagina fora do intervalo: {page_index}")
            page = document.load_page(page_index)
            image, image_width, image_height = _render_page_gray(page, dpi=dpi)
            geometry = PageGeometry(
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                image_width=image_width,
                image_height=image_height,
            )
            token_regions = _chess_token_regions(page, geometry, padding=padding)
            if not token_regions:
                continue
            candidates = _find_glyph_candidates(
                image,
                min_size=min_size,
                max_size=max_size,
                padding=padding,
            )
            candidates = [
                candidate
                for candidate in candidates
                if any(_rect_center_inside(candidate.bbox_image, region) for region in token_regions)
            ]
            candidates = _filter_candidates_by_board_mode(
                candidates,
                _find_board_regions(image, max_piece_size=max_size),
                board_mode=board_mode,
            )
            detections.extend(
                _classify_candidates(
                    page_index=page_index,
                    image=image,
                    geometry=geometry,
                    candidates=candidates,
                    classifier=classifier,
                    mapping=active_mapping,
                    confidence_threshold=confidence_threshold,
                    source="contextual_visual_model",
                )
            )
    return _dedupe_detections(detections, overlap_threshold=overlap_threshold)


def detect_template_glyphs(
    pdf_path: Union[str, Path],
    template_dir: Union[str, Path],
    mapping: Optional[ReplacementMapping] = None,
    dpi: int = 300,
    threshold: float = 0.85,
    pages: Optional[Sequence[int]] = None,
    overlap_threshold: float = 0.35,
) -> List[Detection]:
    active_mapping = mapping or load_mapping()
    templates = load_template_images(template_dir, class_names=active_mapping.class_names())
    if not templates:
        raise ValueError(f"Nenhum template de imagem encontrado em: {template_dir}")

    detections: List[Detection] = []
    with fitz.open(pdf_path) as document:
        page_indexes = list(pages) if pages is not None else list(range(document.page_count))
        for page_index in page_indexes:
            if page_index < 0 or page_index >= document.page_count:
                raise IndexError(f"Pagina fora do intervalo: {page_index}")
            page = document.load_page(page_index)
            image, image_width, image_height = _render_page_gray(page, dpi=dpi)
            geometry = PageGeometry(
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                image_width=image_width,
                image_height=image_height,
            )
            candidates = _match_templates_on_page(
                page_index=page_index,
                image=image,
                geometry=geometry,
                templates=templates,
                mapping=active_mapping,
                threshold=threshold,
            )
            detections.extend(_dedupe_candidates(candidates, overlap_threshold=overlap_threshold))
    return detections


def _classify_candidates(
    page_index: int,
    image: np.ndarray,
    geometry: PageGeometry,
    candidates: Sequence[_ImageCandidate],
    classifier: GlyphClassifier,
    mapping: ReplacementMapping,
    confidence_threshold: float,
    source: str = "model_classifier",
) -> List[Detection]:
    detections: List[Detection] = []
    for candidate in candidates:
        crop = _crop_candidate(image, candidate.bbox_image)
        if crop is None:
            continue
        result = classifier.classify_crop(crop)
        confidence = float(result["confidence"])
        if confidence < confidence_threshold:
            continue
        class_name = mapping.canonical_class(str(result["class_name"]))
        replacement = mapping.replacement_for_class(class_name)
        if not replacement:
            continue
        bbox_pdf = image_rect_to_pdf(candidate.bbox_image, geometry)
        detections.append(
            Detection(
                page_index=page_index,
                bbox_pdf=bbox_pdf,
                bbox_image=candidate.bbox_image,
                class_name=class_name,
                replacement=replacement,
                confidence=confidence,
                source=source,
                status="accepted",
            )
        )
    return detections


def _find_glyph_candidates(
    image: np.ndarray,
    min_size: int,
    max_size: int,
    padding: int,
) -> List[_ImageCandidate]:
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    binary = _remove_long_lines(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    image_height, image_width = image.shape[:2]
    candidates: List[_ImageCandidate] = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if not _is_glyph_candidate(width, height, area, min_size=min_size, max_size=max_size):
            continue
        x0 = max(0, x - padding)
        y0 = max(0, y - padding)
        x1 = min(image_width, x + width + padding)
        y1 = min(image_height, y + height + padding)
        density = float(area) / float(max(1, width * height))
        candidates.append(
            _ImageCandidate(
                bbox_image=(float(x0), float(y0), float(x1), float(y1)),
                score=density,
            )
        )
    return _dedupe_image_candidates(candidates)


def _remove_long_lines(binary: np.ndarray) -> np.ndarray:
    image_height, image_width = binary.shape[:2]
    line_length = max(40, min(image_width, image_height) // 35)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_length, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_length))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    lines = cv2.bitwise_or(horizontal, vertical)
    return cv2.bitwise_and(binary, cv2.bitwise_not(lines))


def _find_board_regions(
    image: np.ndarray,
    max_piece_size: int,
) -> List[Tuple[float, float, float, float]]:
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    image_height, image_width = image.shape[:2]
    line_length = max(12, min(image_width, image_height) // 70)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_length, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_length))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    grid = cv2.bitwise_or(horizontal, vertical)
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    contours, _hierarchy = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions: List[Tuple[float, float, float, float]] = []
    min_board_size = max(max_piece_size * 2, line_length * 4)
    max_board_width = int(image_width * 0.9)
    max_board_height = int(image_height * 0.9)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width < min_board_size or height < min_board_size:
            continue
        if width > max_board_width or height > max_board_height:
            continue
        ratio = width / float(height)
        if ratio < 0.65 or ratio > 1.35:
            continue
        regions.append((float(x), float(y), float(x + width), float(y + height)))
    return _merge_regions(regions)


def _filter_candidates_by_board_mode(
    candidates: Sequence[_ImageCandidate],
    board_regions: Sequence[Tuple[float, float, float, float]],
    board_mode: Literal["exclude", "include", "all"],
) -> List[_ImageCandidate]:
    if board_mode == "all":
        return list(candidates)
    if not board_regions:
        return list(candidates)
    if board_mode == "include":
        return [
            candidate
            for candidate in candidates
            if any(_rect_center_inside(candidate.bbox_image, board) for board in board_regions)
        ]
    if board_mode == "exclude":
        return [
            candidate
            for candidate in candidates
            if not any(_rect_center_inside(candidate.bbox_image, board) for board in board_regions)
        ]
    raise ValueError(f"Modo de tabuleiro invalido: {board_mode}")


def _merge_regions(
    regions: Sequence[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float]]:
    if not regions:
        return []
    ordered = sorted(regions, key=lambda rect: (rect[1], rect[0]))
    merged: List[Tuple[float, float, float, float]] = []
    for region in ordered:
        for index, existing in enumerate(merged):
            if _iou(region, existing) > 0.2:
                merged[index] = (
                    min(region[0], existing[0]),
                    min(region[1], existing[1]),
                    max(region[2], existing[2]),
                    max(region[3], existing[3]),
                )
                break
        else:
            merged.append(region)
    return merged


def _rect_center_inside(
    rect: Tuple[float, float, float, float],
    container: Tuple[float, float, float, float],
) -> bool:
    x = (rect[0] + rect[2]) / 2.0
    y = (rect[1] + rect[3]) / 2.0
    return container[0] <= x <= container[2] and container[1] <= y <= container[3]


def _iou(
    first: Tuple[float, float, float, float],
    second: Tuple[float, float, float, float],
) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if intersection <= 0:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(1.0, first_area + second_area - intersection)


def _is_glyph_candidate(
    width: int,
    height: int,
    area: int,
    min_size: int,
    max_size: int,
) -> bool:
    if width < min_size or height < min_size:
        return False
    if width > max_size or height > max_size:
        return False
    ratio = width / float(height)
    if ratio < 0.35 or ratio > 2.25:
        return False
    box_area = width * height
    if area < max(12, int(box_area * 0.04)):
        return False
    if area > int(box_area * 0.9):
        return False
    return True


def _dedupe_image_candidates(candidates: Sequence[_ImageCandidate]) -> List[_ImageCandidate]:
    if not candidates:
        return []
    keep = non_max_suppression(
        [candidate.bbox_image for candidate in candidates],
        [candidate.score for candidate in candidates],
        threshold=0.2,
    )
    return [candidates[index] for index in keep]


def _dedupe_detections(
    detections: Sequence[Detection],
    overlap_threshold: float,
) -> List[Detection]:
    if not detections:
        return []
    deduped: List[Detection] = []
    page_indexes = sorted({detection.page_index for detection in detections})
    for page_index in page_indexes:
        page_detections = [
            detection for detection in detections if detection.page_index == page_index
        ]
        keep = non_max_suppression(
            [detection.bbox_image or detection.bbox_pdf for detection in page_detections],
            [detection.confidence for detection in page_detections],
            threshold=overlap_threshold,
        )
        deduped.extend(page_detections[index] for index in keep)
    return deduped


def _crop_candidate(image: np.ndarray, rect: Tuple[float, float, float, float]) -> Optional[Image.Image]:
    x0, y0, x1, y1 = (int(round(value)) for value in rect)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return Image.fromarray(crop, mode="L")


def _iter_page_chars(page: fitz.Page):
    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                chars = list(span.get("chars", []))
                tokens_by_index, offsets_by_index = _token_texts_for_chars(chars)
                for index, char in enumerate(chars):
                    char["font"] = str(span.get("font", ""))
                    char["token_text"] = tokens_by_index.get(index, "")
                    char["token_offset"] = offsets_by_index.get(index, -1)
                    yield char


def _chess_token_regions(
    page: fitz.Page,
    geometry: PageGeometry,
    padding: int,
) -> List[Tuple[float, float, float, float]]:
    regions: List[Tuple[float, float, float, float]] = []
    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                chars = list(span.get("chars", []))
                for token, bbox_pdf in _tokens_with_pdf_bbox(chars):
                    if not _looks_like_chess_notation(token):
                        continue
                    bbox_image = pdf_rect_to_image(bbox_pdf, geometry)
                    regions.append(
                        _pad_image_rect(
                            bbox_image,
                            geometry.image_width,
                            geometry.image_height,
                            padding,
                        )
                    )
    return regions


def _tokens_with_pdf_bbox(chars: Sequence[dict]) -> Iterable[Tuple[str, PdfRect]]:
    token_chars: List[str] = []
    token_boxes: List[PdfRect] = []
    for char in chars:
        value = str(char.get("c", ""))
        if value.isspace():
            yield from _token_with_bbox(token_chars, token_boxes)
            token_chars = []
            token_boxes = []
            continue
        bbox = _pdf_rect_from_char(char)
        if bbox is None:
            continue
        token_chars.append(value)
        token_boxes.append(bbox)
    yield from _token_with_bbox(token_chars, token_boxes)


def _token_with_bbox(
    token_chars: Sequence[str],
    token_boxes: Sequence[PdfRect],
) -> Iterable[Tuple[str, PdfRect]]:
    if not token_chars or not token_boxes:
        return
    yield (
        "".join(token_chars),
        (
            min(box[0] for box in token_boxes),
            min(box[1] for box in token_boxes),
            max(box[2] for box in token_boxes),
            max(box[3] for box in token_boxes),
        ),
    )


def _token_texts_for_chars(chars: Sequence[dict]) -> Tuple[Dict[int, str], Dict[int, int]]:
    tokens: Dict[int, str] = {}
    offsets: Dict[int, int] = {}
    token_indexes: List[int] = []
    token_chars: List[str] = []
    for index, char in enumerate(chars):
        value = str(char.get("c", ""))
        if value.isspace():
            _assign_token(tokens, offsets, token_indexes, token_chars)
            token_indexes = []
            token_chars = []
            continue
        token_indexes.append(index)
        token_chars.append(value)
    _assign_token(tokens, offsets, token_indexes, token_chars)
    return tokens, offsets


def _assign_token(
    tokens: Dict[int, str],
    offsets: Dict[int, int],
    indexes: Sequence[int],
    chars: Sequence[str],
) -> None:
    if not indexes:
        return
    token = "".join(chars)
    for offset, index in enumerate(indexes):
        tokens[index] = token
        offsets[index] = offset


def _looks_like_chess_notation(text: str) -> bool:
    compact = text.strip()
    if not compact:
        return False
    if len(compact) > 48:
        return False
    if re.search(r"\d+\s*\.\s*\.?", compact):
        return True
    if re.search(r"[a-h][1-8]", compact, flags=re.IGNORECASE):
        return True
    if "0-0" in compact or "O-O" in compact:
        return True
    return False


def _looks_like_coordinate_letter(glyph: str, token: str, offset: int) -> bool:
    if len(glyph) != 1 or glyph.lower() not in "abcdefgh":
        return False
    if offset < 0 or offset >= len(token):
        return False
    next_char = token[offset + 1] if offset + 1 < len(token) else ""
    previous_char = token[offset - 1] if offset > 0 else ""
    following = token[offset + 1 : offset + 3]
    if next_char.isdigit() and next_char in "12345678":
        return True
    if next_char.lower() == "x" and len(following) == 2:
        return True
    if previous_char.lower() == "x":
        return True
    return False


def _pdf_rect_from_char(char: object) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(char, dict):
        return None
    bbox = char.get("bbox")
    if not isinstance(bbox, Sequence) or len(bbox) != 4:
        return None
    return tuple(float(value) for value in bbox)  # type: ignore[return-value]


def _pad_image_rect(
    rect: Tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    padding: int,
) -> Tuple[float, float, float, float]:
    x0, y0, x1, y1 = rect
    return (
        max(0.0, x0 - padding),
        max(0.0, y0 - padding),
        min(float(image_width), x1 + padding),
        min(float(image_height), y1 + padding),
    )


def load_template_images(
    template_dir: Union[str, Path],
    class_names: Optional[Iterable[str]] = None,
) -> List[LoadedTemplate]:
    root = Path(template_dir)
    known_classes = sorted(set(class_names or []), key=len, reverse=True)
    templates: List[LoadedTemplate] = []
    for path in _iter_template_files(root):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        templates.append(
            LoadedTemplate(
                class_name=_class_name_for_template(path, root, known_classes),
                path=path,
                image=image,
            )
        )
    return templates


def _match_templates_on_page(
    page_index: int,
    image: np.ndarray,
    geometry: PageGeometry,
    templates: Sequence[LoadedTemplate],
    mapping: ReplacementMapping,
    threshold: float,
) -> List[_TemplateCandidate]:
    candidates: List[_TemplateCandidate] = []
    image_height, image_width = image.shape[:2]
    for template in templates:
        class_name = mapping.canonical_class(template.class_name)
        template_height, template_width = template.image.shape[:2]
        if template_width > image_width or template_height > image_height:
            continue
        for match in find_template_matches(image, template.image, threshold=threshold):
            bbox_image = tuple(float(value) for value in match.bbox)
            bbox_pdf = image_rect_to_pdf(bbox_image, geometry)
            candidates.append(
                _TemplateCandidate(
                    page_index=page_index,
                    bbox_image=bbox_image,  # type: ignore[arg-type]
                    bbox_pdf=bbox_pdf,
                    class_name=class_name,
                    replacement=mapping.replacement_for_class(class_name),
                    confidence=float(match.score),
                )
            )
    return candidates


def _dedupe_candidates(
    candidates: Sequence[_TemplateCandidate],
    overlap_threshold: float,
) -> List[Detection]:
    if not candidates:
        return []
    keep = non_max_suppression(
        [candidate.bbox_image for candidate in candidates],
        [candidate.confidence for candidate in candidates],
        threshold=overlap_threshold,
    )
    return [
        Detection(
            page_index=candidates[index].page_index,
            bbox_pdf=candidates[index].bbox_pdf,
            bbox_image=candidates[index].bbox_image,
            class_name=candidates[index].class_name,
            replacement=candidates[index].replacement,
            confidence=candidates[index].confidence,
            source="template_matching",
            status="accepted",
        )
        for index in keep
    ]


def _render_page_gray(page: fitz.Page, dpi: int) -> Tuple[np.ndarray, int, int]:
    scale = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    samples = np.frombuffer(pixmap.samples, dtype=np.uint8)
    image = samples.reshape(pixmap.height, pixmap.width, pixmap.n)
    if pixmap.n == 1:
        return image[:, :, 0].copy(), pixmap.width, pixmap.height
    if pixmap.n == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), pixmap.width, pixmap.height
    return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY), pixmap.width, pixmap.height


def _iter_template_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        if root.suffix.lower() in TEMPLATE_EXTENSIONS:
            yield root
        return
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEMPLATE_EXTENSIONS:
            yield path


def _class_name_for_template(path: Path, root: Path, known_classes: Sequence[str]) -> str:
    if root.is_dir() and path.parent != root:
        return path.parent.name
    stem = path.stem
    for class_name in known_classes:
        if stem == class_name or stem.startswith(f"{class_name}_") or stem.startswith(f"{class_name}-"):
            return class_name
    return stem
