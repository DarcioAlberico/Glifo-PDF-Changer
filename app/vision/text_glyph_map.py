from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import fitz

from app.models import PdfRect
from app.replacement.mapping import canonical_piece_class
from app.training.dataset import CropAnnotation, load_crop_annotations


TextGlyphKey = Tuple[str, str]
DISALLOWED_RULE_CHARS = {" ", ".", ",", "'", '"', "`", "’", "‘", "“", "”", "-", "–", "—"}


@dataclass(frozen=True)
class TextGlyphRule:
    font: str
    char: str
    class_name: str
    count: int
    confidence: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "font": self.font,
            "char": self.char,
            "class_name": self.class_name,
            "count": self.count,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "TextGlyphRule":
        return cls(
            font=str(data["font"]),
            char=str(data["char"]),
            class_name=str(data["class_name"]),
            count=int(data.get("count", 1)),
            confidence=float(data.get("confidence", 1.0)),
        )


def build_text_glyph_rules(
    annotations_path: Union[str, Path] = "data/annotations/crops.json",
    min_count: int = 2,
    min_purity: float = 0.7,
) -> List[TextGlyphRule]:
    counts: Dict[TextGlyphKey, Counter[str]] = defaultdict(Counter)
    for annotation in load_crop_annotations(annotations_path):
        match = _match_annotation_to_char(annotation)
        if match is None:
            continue
        font, char = match
        if char in DISALLOWED_RULE_CHARS:
            continue
        counts[(font, char)][canonical_piece_class(annotation.class_name)] += 1

    rules: List[TextGlyphRule] = []
    for (font, char), class_counts in counts.items():
        class_name, count = class_counts.most_common(1)[0]
        total = sum(class_counts.values())
        purity = count / float(total)
        if count < min_count or purity < min_purity:
            continue
        rules.append(
            TextGlyphRule(
                font=font,
                char=char,
                class_name=class_name,
                count=count,
                confidence=purity,
            )
        )
    return sorted(rules, key=lambda rule: (rule.font, rule.char, rule.class_name))


def save_text_glyph_rules(
    rules: Iterable[TextGlyphRule],
    output_path: Union[str, Path] = "data/models/text_glyph_rules.json",
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps([rule.to_dict() for rule in rules], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output


def load_text_glyph_rules(
    path: Union[str, Path] = "data/models/text_glyph_rules.json",
) -> Dict[TextGlyphKey, TextGlyphRule]:
    rules_path = Path(path)
    if not rules_path.exists():
        rules = build_text_glyph_rules()
        save_text_glyph_rules(rules, rules_path)
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    rules_by_key: Dict[TextGlyphKey, TextGlyphRule] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        rule = TextGlyphRule.from_dict(item)
        rules_by_key[(rule.font, rule.char)] = rule
    return rules_by_key


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="build-text-glyph-rules")
    parser.add_argument("--annotations", default="data/annotations/crops.json")
    parser.add_argument("--output", default="data/models/text_glyph_rules.json")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--min-purity", type=float, default=0.7)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rules = build_text_glyph_rules(
        annotations_path=args.annotations,
        min_count=args.min_count,
        min_purity=args.min_purity,
    )
    output = save_text_glyph_rules(rules, args.output)
    print(json.dumps({"output": str(output), "rules": len(rules)}, indent=2, ensure_ascii=False))
    return 0


def _match_annotation_to_char(annotation: CropAnnotation) -> Optional[TextGlyphKey]:
    pdf_path = _resolve_pdf_path(annotation.source_pdf)
    if pdf_path is None:
        return None
    with fitz.open(pdf_path) as document:
        if annotation.page_index < 0 or annotation.page_index >= document.page_count:
            return None
        page = document.load_page(annotation.page_index)
        best: Optional[TextGlyphKey] = None
        best_score = 0.0
        for font, char, bbox, token in _iter_page_chars(page):
            if not _looks_like_chess_notation(token):
                continue
            score = _overlap_score(annotation.bbox_pdf, bbox)
            if score > best_score:
                best = (font, char)
                best_score = score
        if best_score < 0.15:
            return None
        return best


def _iter_page_chars(page: fitz.Page):
    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                font = str(span.get("font", ""))
                chars = list(span.get("chars", []))
                tokens_by_index, _offsets_by_index = _token_texts_for_chars(chars)
                for index, char in enumerate(chars):
                    bbox = _rect_from_sequence(char.get("bbox"))
                    if bbox is None:
                        continue
                    yield font, str(char.get("c", "")), bbox, tokens_by_index.get(index, "")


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
    if not compact or len(compact) > 48:
        return False
    if re.search(r"\d+\s*\.\s*\.?", compact):
        return True
    if re.search(r"[a-h][1-8]", compact, flags=re.IGNORECASE):
        return True
    if "0-0" in compact or "O-O" in compact:
        return True
    return False


def _resolve_pdf_path(source_pdf: str) -> Optional[Path]:
    path = Path(source_pdf)
    if path.exists():
        return path
    candidate = Path("PDF") / path.name
    if candidate.exists():
        return candidate
    return None


def _rect_from_sequence(value: object) -> Optional[PdfRect]:
    if not isinstance(value, Sequence) or len(value) != 4:
        return None
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _overlap_score(first: PdfRect, second: PdfRect) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if intersection <= 0:
        return 0.0
    smaller_area = min(_area(first), _area(second))
    return intersection / max(1e-6, smaller_area)


def _area(rect: PdfRect) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


if __name__ == "__main__":
    raise SystemExit(main())
