# Pipeline 3 — Yönlü (Directional) Multi-Ölçek Tophat

**Karma'da kullanım:** 7 görüntü (hepsi DeepCrack)

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir
    │
    ▼
[2] CLAHE
    │
    ▼
[3] Gauss blur
    │
    ▼
[4] Yönlü tophat bankası:
    ┌── 0°  L=9    0°  L=17 ──┐
    │   45° L=9    45° L=17   │  → 8 yönlü kernel
    │   90° L=9    90° L=17   │
    └── 135° L=9   135° L=17 ─┘
       Piksel-max birleştirme
    │
    ▼
[5] Otsu threshold
    │
    ▼
[6] Open + Close + min_area
    │
    ▼
Çıkış
```

## Her Adım — Neden?

| # | Adım | Neden? |
|---|---|---|
| 1-3 | Gri + CLAHE + Blur | Standart önişleme. |
| **4** | **Yönlü tophat** (4 açı × 2 uzunluk) | Çatlak **çizgisel** bir yapıdır — belirli yönelime sahip. Daire SE yerine **çizgi SE** kullanılır. Yönlü kernel: çatlak yönüyle hizalı olduğunda yanıt güçlü, doku gürültüsü her yönde simetrik olduğu için yanıt zayıf. 4 yön: 0° (yatay), 45° (diyagonal), 90° (dikey), 135° (anti-diyagonal). 2 uzunluk: ince (L=9) + uzun (L=17). |
| 5 | Otsu | Yönlü tophat yanıtı daha temiz → Otsu uygun. |
| 6 | Cleanup | Standart. |

## Neden P3 az kullanıldı (7 görüntü)?

- Yönlü kernel **kıvrımlı çatlak**ta yetersiz — saf düz çatlakta üstün.
- DeepCrack'in büyük kısmı dallı/eğri çatlak içerir → P3 kazanan değil.
- Avantajlı olduğu yer: **uzun ve düz** asfalt çatlakları (yol kaplama düzgün yerleştiğinde oluşan baskınlık çatlakları).

## Örnek

`pipeline3_stages_ornegi.png`
