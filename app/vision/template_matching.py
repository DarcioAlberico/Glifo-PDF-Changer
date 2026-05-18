from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from app.vision.postprocess import non_max_suppression


@dataclass
class TemplateMatch:
    bbox: tuple
    score: float


def find_template_matches(
    image: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.85,
    method: int = cv2.TM_CCOEFF_NORMED,
    mask: Optional[np.ndarray] = None,
) -> List[TemplateMatch]:
    result = cv2.matchTemplate(image, template, method, mask=mask)
    y_coords, x_coords = np.where(result >= threshold)
    height, width = template.shape[:2]

    boxes = []
    scores = []
    for x, y in zip(x_coords, y_coords):
        boxes.append((float(x), float(y), float(x + width), float(y + height)))
        scores.append(float(result[y, x]))

    keep = non_max_suppression(boxes, scores, threshold=0.25)
    return [TemplateMatch(bbox=boxes[index], score=scores[index]) for index in keep]
