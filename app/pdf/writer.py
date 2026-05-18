from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

from app.models import ReplacementOperation
from app.replacement.redaction import apply_replacements


def write_replaced_pdf(
    input_pdf: Union[str, Path],
    output_pdf: Union[str, Path],
    operations: Iterable[ReplacementOperation],
    margin: float = 0.5,
) -> Path:
    return apply_replacements(input_pdf, output_pdf, operations, margin=margin)
