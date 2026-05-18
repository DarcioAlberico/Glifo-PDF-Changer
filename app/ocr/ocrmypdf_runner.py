from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional


def run_ocrmypdf(input_pdf: str, output_pdf: str, language: str = "eng", timeout: Optional[int] = None) -> Path:
    command = ["ocrmypdf", "-l", language, input_pdf, output_pdf]
    subprocess.run(command, check=True, timeout=timeout)
    return Path(output_pdf)
