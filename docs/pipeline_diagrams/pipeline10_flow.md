# Pipeline 10 — Dataset-Spesifik Recipe + Input Scaling + Sabit DC Detection

**Karma'da kullanım:** 61 görüntü (32 DeepCrack + 28 CRACK500 + 1 AEL) — **EN POPÜLER PIPELINE**

## Felsefe

> "Her datasetin kendine has önişleme reçetesi olsun (config.json'dan). Önişleme sonrası **çatlak genişliği** DC referansına (5 px) ölçeklenmiş olsun. Sonra **detection tüm dataset'lerde aynı sabit DC params** ile yapılsın."

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
═══ Dataset-Spesifik Preprocess Recipe (config.json) ═══
    "preprocess_recipe": [
        { "op": "auto_gamma",  "target": 151 },
        { "op": "multi_clahe", "tiles": [4, 8, 16], "clip": 3.0 },
        { "op": "unsharp",     "ksize": 5, "amount": 0.6 },
        ...  (dataset'e göre ek adımlar olabilir)
    ]
═════════════════════════════════════════════════════════
    │
    ▼
═══ Input Scaling ═══
    scale = 5.0 / dataset_GT_width
    (CRACK500: 1.0, DeepCrack: 1.0, CrackTree200: 2.5, AEL: 0.8, ...)
    image + mask birlikte yeniden boyutlandırılır
═════════════════════════════════════════════════════════
    │
    ▼
═══ Sabit DC Detection ═══   (HİÇ değişmez)
[1] Gri'ye çevir
[2] Gauss blur k=5
[3] Multi-tophat k=(9, 15, 23)
[4] Frangi σ=(1, 2)
[5] Fusion α=0.3
[6] Percentile threshold üst %4
[7] Open(3) + Close(3) + min_area=150
[8] 1-iter dilate
═════════════════════════════════════════════════════════
    │
    ▼
Çıkış
```

## Her Bileşen — Neden?

| Bileşen | Neden? |
|---|---|
| **Dataset-spesifik recipe** | Her datasetin görüntüleri farklı (CRACK500 = düşük çözünürlük yol kaplama, AEL = mobil kamera, DeepCrack = standart). Recipe her dataset'i kendi ihtiyacına göre düzeltir (gamma şiddeti, CLAHE tile, unsharp). |
| **Input scaling** | DC pipeline tophat k=(9,15,23) **5 px** çatlak genişliği için optimize. Diğer datasetler farklı GT genişliklerine sahip (CrackTree200 = 1.9 px, vs.). scale = 5/GT_width ile çatlağı 5 px'e taşıyoruz → aynı kernel'lar **tüm datasetlerde** doğru ölçekte çalışır. |
| **Sabit DC detection** | Tüm görüntüler DC uzayında + DC ölçeğinde → tek bir parametre seti yeter. Dataset-spesifik tunelama gerekmez. |

## Önemli Tasarım Kararı

P10 = **"sadece girdi değişir, pipeline değişmez."** Detection parametreleri **dataset'ten bağımsız** — sabitler. Bu sayede yeni bir dataset eklemek için sadece **recipe + scale** yazmak yeter, detection aynı.

## Neden CRACK500 ve AEL için **sadece** P10 kazanır?

| | CRACK500 (28 görüntü) | AEL (1 görüntü) |
|---|---|---|
| Görüntü doğası | Düşük çözünürlüklü yol kaplama, homojen | Mobil kamera, farklı bakış açısı |
| Diğer pipeline'lar | Dataset config'leri olmadan optimize edilememiş — fail | Tek görüntü, küçük dataset → P1-P8'in dataset-tunelaması yok |
| P10 avantajı | Recipe + scale ile DC uzayına çekiyor → DC params aynen çalışıyor | Aynı mantık |

DeepCrack'te P10'un payı %21 — diğer dataset'lere göre düşük çünkü DC zaten "kendi pipeline'larının home turf'i".

## Örnek

`pipeline10_stages_ornegi.png`

## Karma'da P10 Egemenliği

| Dataset | P10 payı | Diğer pipeline'lar |
|---|---:|---|
| DeepCrack (152) | 32 (%21) | P2, P4, P5, P6, P7, P8 + P1, P3 |
| CRACK500 (28) | 28 (%100) | Yok |
| AEL (1) | 1 (%100) | Yok |
| **Toplam (181)** | **61 (%34)** | |
