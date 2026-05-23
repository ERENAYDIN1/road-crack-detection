# Pipeline 8 — DC Normalize + Dataset'in Kendi P4 Config'i (Hibrit)

**Karma'da kullanım:** 17 görüntü (hepsi DeepCrack)

## Felsefe

P7 tam sabit DC params kullanır. P8 daha esnek: **önişleme DC** ama **detection dataset'in kendi P4 config'i** (multi-tophat ksizes, frangi sigmas vs. dataset-spesifik).

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir
    │
    ▼
═══ DC-Normalize ═══
[2] Auto-gamma (median → 151)
[3] Multi-CLAHE (4, 8, 16)
[4] Unsharp mask
═════════════════════
    │
    ▼
═══ Dataset'in P4 Config'i ═══   (tophat ksize, frangi sigma vs. dataset-spesifik)
[5] Gauss blur k=p.blur_ksize
[6] Multi-tophat k=p.multi_tophat_ksizes
[7] Frangi σ=p.frangi_sigmas
[8] Fusion α=p.fusion_alpha
[9] Eşikleme (dataset'in tercih ettiği yöntem)
[10] Cleanup (Open + Close + min_area)
[11] Post-dilate p.post_dilate_iter
═════════════════════════════════
    │
    ▼
Çıkış
```

## Hibrit Mantık

- **Girdi tarafı**: Tüm görüntüler DC uzayında → tutarlı istatistik.
- **Detection tarafı**: Her dataset'in **kendi ölçek/eşik parametreleri** korunur → P4'ün dataset-uyumlu detection'ı.

Yani P8 = **P7 önişleme + P4 detection**.

## Ne zaman P8 kazanır (P7'ye karşı)?

- Dataset'in P4 config'i o görüntü için **daha iyi tunelanmış** (örneğin tophat ksize farklı, frangi sigma farklı).
- DeepCrack'te bile bazı görüntülerde DC default ölçeği uymayabilir — dataset config'i yine de DC ile aynı dataset olduğu için optimal.

## Neden 17 görüntü?

DeepCrack'in **orta zorluk** kümesinde P8'in hibriti P7'nin saf sabitliğini geçer. P4'ün post-dilation'ı da burada katkı sağlar.

## Karşılaştırmalı Bakış (P4 vs P7 vs P8)

|  | Önişleme | Detection | Karma'da |
|---|---|---|---|
| P4 | Dataset CLAHE+blur | Dataset P2 + dilate | 12 |
| P7 | DC normalize | Sabit DC params | 16 |
| **P8** | **DC normalize** | **Dataset P4 config** | **17** |

P8 = P4 ve P7'nin "en iyi yanları".

## Örnek

`pipeline8_stages_ornegi.png`
