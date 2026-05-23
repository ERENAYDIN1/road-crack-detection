# Pipeline 4 — P2 + Post-Dilation

**Karma'da kullanım:** 12 görüntü (hepsi DeepCrack)

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1-7] Pipeline 2 zinciri (multi-tophat + Frangi + Otsu + cleanup)
    │
    ▼
[8] POST-DILATION (1 iter, elips 3×3)
    │
    ▼
Çıkış
```

## Tek Fark — Post-Dilation

P2'nin sonunda **1-iter dilate** eklenir.

| Adım | Neden? |
|---|---|
| **Post-dilation** | P2 çatlağın **centerline**'ını (omurga) doğru bulur ama dar bırakır → GT genelde daha geniş işaretlenmiş (anotörler birkaç piksel etrafı da işaretler). Dilation bu **genişlik açığını** kapatır → IoU artar. |

## Görsel/Sayısal Etki

- P2 tipik IoU: 0.78
- P4 (P2 + 1-dilate) tipik IoU: 0.85 (~7 puan artış)

**Dikkat:** 2+ iterasyon dilation precision'ı çok düşürür (FP patlar). 1 iter optimal — `post_dilate_iter=1` config'de sabit.

## Ne zaman P4 kazanır?

- GT genişliği **2-4 px** ölçeğinde — P2'nin centerline 1-2 px → dilation ile 3-4 px yapılır.
- Çatlak ince ve sürekli (kesintisiz) olduğunda en iyi.

## Örnek

`pipeline4_stages_ornegi.png`
