from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict


def export_checkpoint(checkpoint_path: str, output_dir: str, metadata: Dict[str, object]) -> Path:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint_path)
    target_checkpoint = target_dir / checkpoint.name
    shutil.copy2(checkpoint, target_checkpoint)
    (target_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target_checkpoint
