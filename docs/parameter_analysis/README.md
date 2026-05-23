# Parameter Analysis

Three ablation studies, each applied to the same 3 DeepCrack images.

## A. Tophat Kernel Size — `tophat_kernel_size/`

| Value | Effect | IoU trend |
|-------|--------|-----------|
| **k = 9** | Too small — only thin cracks detected, thick crack body missed | Low |
| **k = 15** ⭐ | Matches average asphalt crack width — full crack captured | **Highest** |
| **k = 25** | Too large — picks up non-crack dark texture (shadows, grain) → false positives | Low (precision drops) |

**Decision: k = 15.** Fixed as `tophat_ksize: 15` in config.  
Visuals: `tophat_kernel_size/*.png` · Metrics: `metrics.csv`

## B. Threshold Method — `threshold_method/`

| Method | Logic | Limitation |
|--------|-------|------------|
| **Otsu** | Splits histogram into 2 classes automatically | Fails when not bimodal; drifts at low contrast |
| **Adaptive (Gaussian)** | Threshold based on local window mean | Noise-sensitive; false positives on local texture |
| **Percentile (top 1.5%)** ⭐ | Top percentile of tophat output = foreground | **Noise-robust**, consistent on asphalt |

**Decision: Percentile.** Tophat output is not bimodal — Otsu drifts. Percentile naturally fits this distribution. Fixed as `percentile_top: 1.5`.

## C. Frangi Ridge Filter Contribution — `frangi_contribution/`

| Config | Structure | Trend |
|--------|-----------|-------|
| **P1 (tophat only)** | Contrast-based | Lower recall, higher precision |
| **P2 (tophat + Frangi)** ⭐ | Contrast + ridge shape | **Higher recall**, slightly lower precision |

**Decision: P2 (with Frangi).** IoU typically improves by 5–10 points. The Frangi vesselness filter captures the linear structure of cracks (Hessian eigenvalue ratio) and works complementarily with tophat.  
Visuals: `frangi_contribution/*.png`

## Numerical Evidence

See `metrics.csv` — columns: `study, sample, value, iou, f1`

## Visual Evidence

Each study contains 3 side-by-side comparison panels (`*.png`):
- Left: original image + ground truth
- Right: segmentation output for each parameter value with IoU label
