# Pipeline 7 — DC Uzayına Çek + Sabit DC Parametreleriyle Detection

**Karma'da kullanım:** 16 görüntü (hepsi DeepCrack)

## Felsefe

> "Ortak pipeline yapmaya gerek yok. DeepCrack'te en iyi pipeline'ı kuralım, **diğer datasetleri DeepCrack-benzeri hale getirip** aynı pipeline'ı çalıştıralım."

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir
    │
    ▼
═══ DC-Normalize (görüntüyü DC uzayına çek) ═══
[2] Auto-gamma (median → 151)
[3] Multi-CLAHE (4, 8, 16)
[4] Unsharp mask (amount=0.6)
═══════════════════════════════════════════════
    │
    ▼
═══ Sabit DC-Detection (tüm dataset'lerde aynı) ══
[5] Gauss blur k=5
[6] Multi-tophat k=(9, 15, 23)         ← DC config
[7] Frangi σ=(1, 2)                    ← DC config
[8] Fusion α=0.3 (tophat %70 ağırlık)  ← DC config
[9] Percentile threshold üst %4        ← DC config
[10] Open(3) + Close(3) + min_area=150
[11] 1-iter dilate
═══════════════════════════════════════════════
    │
    ▼
Çıkış
```

## Her Adım — Neden?

| # | Adım | Neden? |
|---|---|---|
| 2-4 | DC-Normalize | (P6 ile aynı mantık) — her görüntüyü DC istatistiklerine taşı. |
| **5-11** | **Sabit DC detection** | DeepCrack'te en iyi sonucu veren parametre setini **sabit** kullan. Dataset-spesifik tunelama **yok**. Mantık: tüm görüntüler DC uzayında olduğu için aynı parametre tüm görüntülerde çalışmalı. |

## P6 ve P7 Farkı

| | P6 | P7 |
|---|---|---|
| Önişleme | DC booster | DC normalize |
| Detection | P5 (bilateral + hysteresis) | Sabit DC params (tophat + Frangi + percentile) |
| Esneklik | Detection dataset config'inden | Detection her zaman aynı (sabit) |
| Felsefe | Hibrit | Tam DC-uzayı |

## Neden 16 görüntüde kazandı?

DeepCrack'in **kolay-orta zorluk** çatlakları için sabit DC params zaten optimal. Booster yerine sade normalize yeterli oluyor — pre-overprocess'i önlüyor.

## Diğer datasetlerde uygulanışı

CRACK500/AEL gibi datasetlerde **P10** P7'nin bir adım ötesine geçer: dataset-spesifik **preprocess recipe** + **input scaling** ekler. P7 yalnız DC-uzayında durur, P10 farklı dataset'leri tam olarak DC ölçeğine taşır.

## Örnek

`pipeline7_stages_ornegi.png`
