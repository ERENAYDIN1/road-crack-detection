# Pipeline 2 — Multi-Ölçek Tophat + Frangi Ridge Filtresi

**Karma'da kullanım:** 23 görüntü (hepsi DeepCrack)

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir
    │
    ▼
[2] CLAHE (clip=3.0, tile=8×8)
    │
    ▼
[3] Gauss blur (k=5)
    │
    ├──────────────┬────────────────┐
    ▼              ▼                ▼
[4a] Multi-tophat  [4b] Frangi ridge (σ=1, 2, 3)
   k=7,13,21       (piksel-bazlı vesselness)
    │                  │
    └────────┬─────────┘
             ▼
[5] Fusion (α=0.5):  (1-α)·tophat + α·frangi
             │
             ▼
[6] Otsu threshold (otomatik kesim)
             │
             ▼
[7] Open(3) + Close(3) + min_area(150)
             │
             ▼
Çıkış
```

## Her Adım — Neden?

| # | Adım | Neden? |
|---|---|---|
| 1-3 | Gri + CLAHE + Blur | (P1 ile aynı) — sahneyi normalize et, doku gürültüsünü bastır. |
| **4a** | **Multi-ölçek black-tophat** (k=7,13,21) | P1'in tek-ölçek zaafını giderir. Asfaltta çatlak genişliği değişken (ince saçaklar + ana çatlak gövdesi). 3 farklı kernel'in piksel-max'i, **tüm genişliklerdeki** çatlağı tek geçişte yakalar. |
| **4b** | **Frangi vesselness** (σ=1,2,3) | Hessian özdeğerlerinden **çizgi/ridge** yapısını puanlar. Çatlak doğası gereği ridge → recall artışı. Tophat ile birlikte: tophat kontrastı, Frangi şekli yakalar. |
| **5** | **Fusion (α=0.5)** | İki sinyali piksel-bazlı birleştirmek complementer bilgileri kombine eder. α=0.5 yarı-yarıya (tophat ve Frangi her ikisi de güvenilir). |
| **6** | **Otsu threshold** | Fusion çıktısı genelde bimodal (foreground = çatlak yanıtı, background = noise) — Otsu bu durumda doğal seçim. P1'deki percentile yerine kullanılır çünkü dağılım daha temiz. |
| 7 | Cleanup | (P1 ile aynı) |

## P1'e göre fark

| | P1 | P2 |
|---|---|---|
| Tophat ölçeği | Tek (k=15) | Multi (7, 13, 21) |
| Ridge filtresi | Yok | Frangi var |
| Threshold | Percentile | Otsu |
| Recall | Düşük (ince çatlağı kaçırır) | Yüksek |
| Precision | Yüksek | Biraz düşük (false ridge yanıtı olabilir) |

Bu fark `parametre_karsilastirma/C_frangi_katkisi/` altında görsel olarak gösterilmiştir.

## Örnek

`pipeline2_stages_ornegi.png`
