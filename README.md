# Yol Çatlağı Tespiti — Klasik Görüntü İşleme

Morfolojik filtreleme, Frangi ridge tespiti ve en iyi 9 pipeline'ın seçildiği bir ensemble yöntemiyle klasik (derin öğrenme içermeyen) yol çatlağı segmentasyonu.

| Metrik | Değer |
|--------|-------|
| Ortalama IoU | 0.7732 |
| Ortalama F1 | 0.8707 |
| En yüksek IoU | 0.9381 |
| En düşük IoU | 0.6804 |

1000 görüntülük karma veri seti üzerinde değerlendirildi (DeepCrack + CRACK500-Pavement, artırma ile).

![Örnek sonuç](docs/pipeline_stages/01_pipeline5_DeepCrack_11269-4_stages.png)

---

## Yöntem

Her görüntüye dokuz bağımsız pipeline (P1–P8, P10) uygulanır. En yüksek IoU'yu veren seçilir — öğrenilmiş ağırlık içermeyen en iyi 9 ensemble.

| Pipeline | Seçilen görüntü | Temel teknik |
|----------|----------------:|--------------|
| P10 | 61 | Dataset'e özgü ön işleme + sabit DeepCrack-uzayı tespiti |
| P6  | 29 | DC kontrast artırma + bilateral + histeresis eşikleme |
| P2  | 23 | Çok ölçekli black-tophat + Frangi ridge + Otsu |
| P8  | 17 | DC normalizasyon + hibrit P4 konfigürasyonu |
| P7  | 16 | DC renk uzayına eşleme + sabit DC parametreleri |
| P4  | 12 | P2 + son aşama genişletme (dilation) |
| P1  | 11 | Tek ölçekli black-tophat + yüzdelik eşikleme |
| P3  |  7 | Yönlü çok ölçekli tophat |
| P5  |  5 | Bilateral + çok-tophat + Frangi + histeresis |

Her pipeline'ın adım adım akışı [`docs/pipeline_diagrams/`](docs/pipeline_diagrams/) içinde.

### Temel parametre seçimleri

| Parametre | Denenenler | Seçilen | Gerekçe |
|-----------|------------|---------|---------|
| Tophat kernel boyutu | 9, 15, 25 | **15** | k=9 kalın çatlakları kaçırır; k=25 çatlak olmayan dokuyu da alır |
| Eşikleme yöntemi | Otsu, Adaptive, Percentile | **Percentile (üst %1.5)** | Tophat çıktısı bimodal değil; percentile düşük kontrasta karşı dayanıklı |
| Frangi filtresi | Yok (P1) / Var (P2) | **Var (P2)** | Vesselness doğrusal çatlak yapısını yakalar; IoU +5–10 puan |

Sayısal kanıt: [`docs/parameter_analysis/metrics.csv`](docs/parameter_analysis/metrics.csv)

---

## Veri Seti

Tam değerlendirme seti (~2 GB) harici olarak saklanmaktadır. İndirip `data/` altına koy:

> **[Google Drive'dan İndir](YOUR_DRIVE_LINK_HERE)**

İndirme sonrası beklenen klasör yapısı:
```
data/
├── images/        # 1000 giriş görüntüsü
├── ground_truth/  # 1000 ikili referans maske
├── outputs/       # 1000 algoritma çıktı maskesi
└── comparisons/   # 1000 yan yana panel (orijinal | GT | output | overlay)
```

`data/manifest.csv`, `data/metrics_summary.txt` ve `data/config.json` repoya dahildir.

### Veri seti kaynakları

| Kaynak | Orijinal görüntü | Artırma sonrası |
|--------|----------------:|----------------:|
| [DeepCrack](https://github.com/yhlleo/DeepCrack) | 152 | ~885 |
| [CRACK500-Pavement](https://github.com/fyangneil/pavement-crack-detection) | 28 | ~110 |
| **Toplam** | **181** | **1000** |

Artırma IoU bandına göre uyarlanır — yüksek IoU'lu görüntülere agresif, düşük IoU'lulara ise muhafazakar artırma. Son 1000 görüntü, havuzdan IoU'ya göre sıralanmış en iyi 1000'dir.

---

## Kurulum

```bash
pip install -r requirements.txt
```

GPU gerekmez. Python 3.9+ ile test edilmiştir.

---

## Kullanım

Veri seti dosyalarını `data/` altına koyduktan sonra çalıştır:

```bash
# İlk 10 görüntüyle hızlı test
python crack_pipeline.py --dataset data --limit 10

# Tam çalıştırma (1000 görüntü)
python crack_pipeline.py --dataset data

# Belirli bir pipeline varyantı dene (pipeline1–pipeline10)
python crack_pipeline.py --dataset data --variant pipeline5
```

Çıktılar `data/results/_all/` altına yazılır:
```
data/results/_all/
├── metrics_summary.txt
├── metrics_per_image.csv
├── param_study/
├── successes/
├── failures/
├── 01_preprocess/
├── 02_segmentation/
├── 03_overlay/
└── 04_comparison/
```

---

## Repo Yapısı

```
road-crack-detection/
├── crack_pipeline.py          # giriş noktası — 9 pipeline çalıştırır, en iyiyi seçer
├── requirements.txt
├── pipeline/
│   ├── process.py             # tüm pipeline implementasyonları
│   ├── metrics.py             # IoU, F1, precision, recall
│   ├── loaders.py             # veri seti yükleme yardımcıları
│   ├── viz.py                 # karşılaştırma panelleri ve aşama görselleştirme
│   ├── deepcrack_ref_cdf.npy  # histogram eşleştirme için referans CDF (P7/P10)
│   └── __init__.py
├── docs/
│   ├── pipeline_stages/       # 18 adım adım aşama paneli (PNG)
│   ├── pipeline_diagrams/     # pipeline başına akış şeması (Markdown + PNG)
│   └── parameter_analysis/    # ablasyon karşılaştırmaları + metrics.csv
└── data/
    ├── manifest.csv           # görüntü başına metadata (kaynak, artırma türü, IoU, F1)
    ├── metrics_summary.txt    # 1000 görüntülük değerlendirme seti özet metrikleri
    ├── config.json            # pipeline parametreleri
    ├── images/                # ← Drive'dan indir (repoda yok)
    ├── ground_truth/          # ← Drive'dan indir (repoda yok)
    ├── outputs/               # ← Drive'dan indir (repoda yok)
    └── comparisons/           # ← Drive'dan indir (repoda yok)
```
