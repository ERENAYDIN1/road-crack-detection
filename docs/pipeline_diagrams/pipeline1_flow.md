# Pipeline 1 — Tek-Ölçek Black-Tophat Temel Hattı

**Karma'da kullanım:** 11 görüntü (hepsi DeepCrack)

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir (BGR → Gray)
    │
    ▼
[2] CLAHE (clip=3.0, tile=8×8)
    │
    ▼
[3] Gauss blur (k=5)
    │
    ▼
[4] Black-tophat (k=15, ellipse)
    │
    ▼
[5] Percentile threshold (üst %1.5)
    │
    ▼
[6] Morphological open (k=3) + close (k=3)
    │
    ▼
[7] Connected component filter (area ≥ 150 px)
    │
    ▼
Çıkış (0/255 binary mask)
```

## Her Adım — Neden?

| # | Adım | Neden? |
|---|---|---|
| 1 | **Gri'ye çevir** | Çatlak luminans odaklı bir fenomen — renk bilgisi gürültü ekler. Tek kanalla işlem hem hızlı hem yeterli. |
| 2 | **CLAHE (lokal kontrast)** | Asfalt sahnelerinde gölge/aydınlatma değişimi var. CLAHE küçük bloklarda kontrastı normalize ederek pipeline'ı aydınlatmaya bağımsız kılar. |
| 3 | **Gauss blur** | Yüksek frekanslı sensör/asfalt dokusunu temizler. k=5 ince çatlağı korurken sadece nokta-gürültüyü bastırır. |
| 4 | **Black-tophat** | Açık arka planda **koyu ince yapıyı** çıkaran morfolojik filtre (closing - I). Asfaltta çatlak için klasik tercih. Kernel ≈ en kalın çatlak genişliği. |
| 5 | **Percentile threshold (üst %1.5)** | Tophat çıktısının üst yüzdeliği foreground. Otsu/Adaptive'in aksine bimodalite/yerel istatistik varsayımı yok → gürültüye dirençli. |
| 6 | **Open + Close morfolojisi** | Open: küçük gürültü adacıklarını siler. Close: kırık çatlak kenarlarını birleştirir. |
| 7 | **Min alan filtresi** | Çatlak küçük bir piksel kümesi değil — 150 px altı bileşenler %99 gürültüdür. |

## Örnek Görsel

`pipeline1_stages_ornegi.png` — her aşamanın çıktısı yan yana.

## Sınırlılıkları

- Tek ölçek: dallı/değişken genişlikli çatlakta recall düşük.
- Sadece tophat → düşük kontrastlı çatlağı kaçırır.
- Bu sınırlılıkları aşmak için P2 (multi-ölçek + Frangi), P5 (hysteresis), P10 (DC-uzayı) geliştirilmiştir.
