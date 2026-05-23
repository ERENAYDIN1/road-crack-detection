# Pipeline 5 — Bilateral + Hysteresis Çift-Eşik (Recall Odaklı)

**Karma'da kullanım:** 5 görüntü (hepsi DeepCrack)

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir
    │
    ▼
[2] Bilateral filtre (d=9, σc=σs=50) ← Gauss DEĞİL
    │
    ▼
[3] Multi-tophat (k=7,13,21) ─┬─→ [4] Frangi (σ=1,2,3)
                              │            │
                              ▼            ▼
[5] Fusion (α=0.5)
    │
    ▼
[6] HYSTERESIS ÇİFT-EŞİK:
    │    high = üst %1.0  (güvenli tohum)
    │    low  = üst %6.0  (aday set)
    │    8-conn ile tohuma bağlı adayları kurtarır
    ▼
[7] Close (k=5) — kırık çatlağı bağla
    │
    ▼
[8] Min area = 20 (P1'in 150'sine göre çok düşük)
    │
    ▼
[9] Post-dilate (2 iter)
    │
    ▼
Çıkış
```

## Her Adım — Neden?

| # | Adım | Neden? |
|---|---|---|
| **2** | **Bilateral filtre** (Gauss yerine) | Gauss kenarları siler — çatlak kenarını da bulanıklaştırır. Bilateral **kenar-koruyan** smooth: piksel benzerliğine göre ağırlıklandırır, çatlak kenarını sertte tutar. Recall için kritik. |
| 3-5 | Multi-tophat + Frangi + Fusion | P2 ile aynı mantık. |
| **6** | **Hysteresis çift-eşik** | Tek eşik bir gerçeklik kabul eder. Hysteresis Canny ruhunu izler: **güvenli (high)** tohumlar belirle → **bağlantılı (low)** adayları onlara bağla. Sonuç: izole gürültü elenir, sürekli çatlak korunur. |
| 7 | **Close (k=5)** | Kırık çatlakları köprü ile bağla — recall artışı. |
| 8 | **Min area = 20** | Hysteresis sonrası çatlak adaları küçük olabilir — 150 çok agresif olur. 20 dengeli. |
| 9 | **Post-dilate (2 iter)** | Hysteresis dar çatlak verir — GT genişliğine ölçeklendir (P4'teki 1-iter'den daha agresif, çünkü daha dar başlıyoruz). |

## Felsefe: Recall > Precision

P5 **recall'u maksimize etmek** için tasarlandı. P2'nin gözden kaçırdığı düşük-kontrastlı çatlakları yakalar. Yan etki: precision biraz düşük.

## Ne zaman P5 kazanır?

- Düşük kontrastlı çatlak (loş veya benekli asfalt).
- Çatlağın belirli kısmı GT'de işaretli ama görüntüde silik → hysteresis kurtarır.

## Neden az kullanıldı (5)?

DeepCrack genelde kontrastlı çatlak içerir → P5'in recall odaklı tasarımı çoğu yerde gereksiz; basit P1/P2/P4 yeter. Düşük kontrastlı azınlık görüntülerde P5 birinci.

## Örnek

`pipeline5_stages_ornegi.png`
