"""One-line text recognition for the boss banner (PP-OCR small, offline, models ship with rapidocr)."""

from __future__ import annotations

import cv2
import numpy as np

from . import darkest

class TextReader:
    def __init__(self) -> None:
        from rapidocr import RapidOCR

        self._ocr = RapidOCR(
            params={
                "Global.log_level": "critical",
                "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )

    def read(self, image: np.ndarray, height: int = 48) -> tuple[str, float]:
        scale = height / image.shape[0]
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        result = self._ocr(small, use_det=False, use_cls=False, use_rec=True)
        if not getattr(result, "txts", None):
            return "", 0.0
        return str(result.txts[0]).strip(), float(result.scores[0])


def tight(image: np.ndarray, threshold: int = 165, margin: int = 14) -> np.ndarray:
    """Cut the empty ends off a line of white text so the recogniser spends its width on letters."""
    columns = np.flatnonzero((darkest(image) > threshold).sum(axis=0) >= 2)
    if len(columns) < 20:
        return image
    return image[:, max(0, columns[0] - margin) : columns[-1] + margin]


def ink_of(image: np.ndarray) -> np.ndarray:
    """Where the white letters are, coarse enough to ignore a pixel of sway."""
    mask = (darkest(image) > 165).astype(np.float32)
    return cv2.resize(mask, (235, 18), interpolation=cv2.INTER_AREA)


def still_there(old: np.ndarray, now: np.ndarray) -> float:
    """How much of the old lettering is still lit, 0..1. Things drawn over the text leave it lit; new text does not."""
    if old.shape != now.shape:
        return 0.0
    return float(np.minimum(old, now).sum() / (old.sum() + 1e-6))
