"""Karşılaştırma görselleri: orijinal | GT | tahmin | overlay tek panelde."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


def overlay(image_bgr: np.ndarray, mask: np.ndarray,
            color=(0, 0, 255), alpha: float = 0.5) -> np.ndarray:
    """Maske olan pikselleri verilen renkle alpha-blend ederek bindirir."""
    out = image_bgr.copy()
    m = (mask > 0)
    if not np.any(m):
        return out
    color_layer = np.zeros_like(out)
    color_layer[:] = color
    out[m] = (alpha * color_layer[m] + (1 - alpha) * out[m]).astype(np.uint8)
    return out


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 2:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """Üst-sol köşeye küçük etiket bandı çizer."""
    out = img.copy()
    h, w = out.shape[:2]
    band_h = max(20, h // 18)
    cv2.rectangle(out, (0, 0), (w, band_h), (0, 0, 0), -1)
    cv2.putText(out, text, (6, band_h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def comparison_panel(image_bgr: np.ndarray,
                     gt_mask: np.ndarray,
                     pred_mask: np.ndarray,
                     metrics: Dict[str, float],
                     title: str = "") -> np.ndarray:
    """4-panel: original | GT | pred | overlay  (yan yana, eşit boy)."""
    h, w = image_bgr.shape[:2]
    a = _label(image_bgr, "Orijinal")
    b = _label(_to_bgr(gt_mask), "Ground Truth")
    c = _label(_to_bgr(pred_mask), "Output")
    d = overlay(image_bgr, pred_mask, color=(0, 0, 255), alpha=0.55)
    d = overlay(d,        gt_mask,  color=(0, 255, 0), alpha=0.35)
    d = _label(d, "Overlay  (yesil=GT, kirmizi=output)")

    panel = np.hstack([a, b, c, d])

    foot_h = 28
    footer = np.zeros((foot_h, panel.shape[1], 3), dtype=np.uint8)
    txt = (f"{title}    "
           f"IoU={metrics['iou']:.3f}  Dice={metrics['dice']:.3f}  "
           f"P={metrics['precision']:.3f}  R={metrics['recall']:.3f}  "
           f"F1={metrics['f1']:.3f}")
    cv2.putText(footer, txt, (8, foot_h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([panel, footer])


def stages_panel(stages, title: str = "") -> np.ndarray:
    """Pipeline ara çıktıları paneli. v1 ve v2 stages için ortak çalışır."""
    cells = [
        _label(_to_bgr(stages.gray),       "1) Gri"),
        _label(_to_bgr(stages.clahe),      "2) CLAHE"),
        _label(_to_bgr(stages.blurred),    "3) Blur"),
    ]
    if hasattr(stages, "dir_tophat"):
        # v3: directional tophat → binary → final
        cells += [
            _label(_to_bgr(stages.dir_tophat), "4) Yonlu tophat"),
            _label(_to_bgr(stages.binary_raw), "5) Otsu"),
            _label(_to_bgr(stages.final),      "6) Son-isleme"),
        ]
        panel = np.hstack(cells)
        if title:
            bar = np.zeros((24, panel.shape[1], 3), dtype=np.uint8)
            cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            panel = np.vstack([bar, panel])
        return panel
    if hasattr(stages, "frangi"):
        # v2: tophat | frangi | fused | binary | final
        cells += [
            _label(_to_bgr(stages.tophat),     "4) Multi-tophat"),
            _label(_to_bgr(stages.frangi),     "5) Frangi"),
            _label(_to_bgr(stages.fused),      "6) Fused"),
            _label(_to_bgr(stages.binary_raw), "7) Esikleme"),
            _label(_to_bgr(stages.final),      "8) Son-isleme"),
        ]
    else:
        # v1: tophat | binary | final
        cells += [
            _label(_to_bgr(stages.tophat),     "4) Black-tophat"),
            _label(_to_bgr(stages.binary_raw), "5) Esikleme"),
            _label(_to_bgr(stages.final),      "6) Son-isleme"),
        ]
    panel = np.hstack(cells)
    if title:
        h = panel.shape[0]
        bar = np.zeros((24, panel.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        panel = np.vstack([bar, panel])
    return panel
