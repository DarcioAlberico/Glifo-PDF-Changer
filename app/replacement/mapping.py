from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union


DEFAULT_REPLACEMENTS: Dict[str, str] = {
    "king": "K",
    "queen": "Q",
    "rook": "R",
    "bishop": "B",
    "knight": "N",
    "pawn": "P",
}

DEFAULT_SOURCE_GLYPHS: Dict[str, str] = {
    "\u2654": "king",
    "\u2655": "queen",
    "\u2656": "rook",
    "\u2657": "bishop",
    "\u2658": "knight",
    "\u2659": "pawn",
    "\u265a": "king",
    "\u265b": "queen",
    "\u265c": "rook",
    "\u265d": "bishop",
    "\u265e": "knight",
    "\u265f": "pawn",
}

CLASS_ALIASES: Dict[str, str] = {
    "white_king": "king",
    "black_king": "king",
    "white_queen": "queen",
    "black_queen": "queen",
    "white_rook": "rook",
    "black_rook": "rook",
    "white_bishop": "bishop",
    "black_bishop": "bishop",
    "white_knight": "knight",
    "black_knight": "knight",
    "white_pawn": "pawn",
    "black_pawn": "pawn",
}


@dataclass
class ReplacementMapping:
    replacements: Dict[str, str]
    source_glyphs: Dict[str, str]

    def canonical_class(self, class_name: str) -> str:
        return canonical_piece_class(class_name)

    def replacement_for_class(self, class_name: str) -> str:
        return self.replacements.get(self.canonical_class(class_name), "")

    def class_for_glyph(self, glyph: str) -> Optional[str]:
        class_name = self.source_glyphs.get(glyph)
        if class_name is None:
            return None
        return self.canonical_class(class_name)

    def glyphs(self) -> Iterable[str]:
        return self.source_glyphs.keys()

    def class_names(self) -> List[str]:
        return sorted(self.replacements.keys())

    def to_dict(self) -> Dict[str, Dict[str, str]]:
        return {
            "replacements": dict(self.replacements),
            "source_glyphs": dict(self.source_glyphs),
        }

    def save(self, path: Union[str, Path]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def default_mapping() -> ReplacementMapping:
    return ReplacementMapping(
        replacements=dict(DEFAULT_REPLACEMENTS),
        source_glyphs=dict(DEFAULT_SOURCE_GLYPHS),
    )


def load_mapping(path: Optional[Union[str, Path]] = None) -> ReplacementMapping:
    if path is None:
        default_path = Path(__file__).resolve().parents[1] / "config" / "default_mapping.json"
        path = default_path

    mapping_path = Path(path)
    if not mapping_path.exists():
        return default_mapping()

    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    if "replacements" in data:
        replacements = dict(data.get("replacements", {}))
        source_glyphs = dict(data.get("source_glyphs", {}))
    else:
        replacements = dict(data)
        source_glyphs = dict(DEFAULT_SOURCE_GLYPHS)

    merged_replacements = dict(DEFAULT_REPLACEMENTS)
    for class_name, replacement in replacements.items():
        merged_replacements[canonical_piece_class(class_name)] = _normalize_replacement(
            class_name,
            str(replacement),
        )

    merged_source_glyphs = dict(DEFAULT_SOURCE_GLYPHS)
    for glyph, class_name in source_glyphs.items():
        merged_source_glyphs[str(glyph)] = canonical_piece_class(str(class_name))
    return ReplacementMapping(
        replacements=merged_replacements,
        source_glyphs=merged_source_glyphs,
    )


def canonical_piece_class(class_name: str) -> str:
    return CLASS_ALIASES.get(class_name, class_name)


def _normalize_replacement(class_name: str, replacement: str) -> str:
    if class_name in CLASS_ALIASES and len(replacement) == 1 and replacement.isalpha():
        return replacement.upper()
    return replacement
