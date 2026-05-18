from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

from PIL import Image, ImageDraw, ImageFont


def generate_glyph_classification_dataset(
    glyphs: Dict[str, str],
    output_dir: str,
    font_path: str = "",
    sizes: Iterable[int] = (18, 24, 32, 48),
) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for class_name, glyph in glyphs.items():
        class_dir = target / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for size in sizes:
            font = _load_font(font_path, size)
            image = Image.new("L", (size * 2, size * 2), color=255)
            draw = ImageDraw.Draw(image)
            draw.text((size // 2, size // 3), glyph, fill=0, font=font)
            image.save(class_dir / f"{class_name}_{size}.png")


def _load_font(font_path: str, size: int):
    if font_path:
        return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()
