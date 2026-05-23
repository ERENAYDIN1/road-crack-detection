"""İkili maskeler için segmentasyon metrikleri.

Tahmin (pred) ve ground-truth (gt) parametre olarak {0,255} uint8 alır.
Boş GT durumlarına dikkatli — CSD'de noncrack* görselleri tamamen sıfır.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """IoU, Dice, Precision, Recall, F1, piksel doğruluğu döndürür.

    GT tamamen boşsa (noncrack):
    - IoU/Dice/F1 1.0 kabul edilir eğer pred de boşsa, aksi halde 0.0
    - Precision pred boşsa 1.0 sayılır.
    """
    pb = (pred > 0).astype(np.uint8)
    gb = (gt > 0).astype(np.uint8)

    tp = int(np.sum((pb == 1) & (gb == 1)))
    fp = int(np.sum((pb == 1) & (gb == 0)))
    fn = int(np.sum((pb == 0) & (gb == 1)))
    tn = int(np.sum((pb == 0) & (gb == 0)))

    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    accuracy = (tp + tn) / pb.size

    # Yanlış alarm oranı (FPR) — özellikle CSD noncrack* için kritik
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "fpr": float(fpr),
        "gt_pixels": int(np.sum(gb)),
        "pred_pixels": int(np.sum(pb)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def summarize(rows):
    """Per-image dict'lerden ortalama / medyan / yüzdelik özet üretir."""
    if not rows:
        return {}
    keys = ("iou", "dice", "precision", "recall", "f1", "accuracy", "fpr")
    arr = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in keys}
    out = {"n": len(rows)}
    for k, v in arr.items():
        out[f"{k}_mean"]   = float(v.mean())
        out[f"{k}_median"] = float(np.median(v))
        out[f"{k}_p05"]    = float(np.percentile(v, 5))
        out[f"{k}_p95"]    = float(np.percentile(v, 95))
    return out
