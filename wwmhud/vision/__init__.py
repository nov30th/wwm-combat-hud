"""Readers that turn HUD pixels into plain values. No state, no timing: one frame in, one reading out."""

import cv2
import numpy as np


def darkest(image: np.ndarray) -> np.ndarray:
    """Per-pixel minimum of the three colours: high only where something is white. Much faster than numpy's min."""
    b, g, r = cv2.split(image)
    return cv2.min(cv2.min(b, g), r)
