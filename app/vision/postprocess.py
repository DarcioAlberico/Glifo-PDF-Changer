from __future__ import annotations

from typing import Iterable, List, Tuple


Box = Tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    a_area = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    b_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = a_area + b_area - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def non_max_suppression(
    boxes: Iterable[Box],
    scores: Iterable[float],
    threshold: float = 0.5,
) -> List[int]:
    indexed = sorted(enumerate(zip(boxes, scores)), key=lambda item: item[1][1], reverse=True)
    keep: List[int] = []
    kept_boxes: List[Box] = []
    for original_index, (box, _score) in indexed:
        if all(iou(box, kept) <= threshold for kept in kept_boxes):
            keep.append(original_index)
            kept_boxes.append(box)
    return keep
