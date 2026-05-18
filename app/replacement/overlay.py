from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

from app.models import ReplacementOperation
from app.replacement.redaction import apply_replacements


def apply_overlays(
    input_pdf: Union[str, Path],
    output_pdf: Union[str, Path],
    operations: Iterable[ReplacementOperation],
) -> Path:
    overlay_operations = []
    for operation in operations:
        operation.mode = "overlay"
        overlay_operations.append(operation)
    return apply_replacements(input_pdf, output_pdf, overlay_operations, margin=0.0)
