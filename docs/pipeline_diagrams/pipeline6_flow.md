# Pipeline 6 — DeepCrack-Kontrast Booster + P5

**Karma'da kullanım:** 29 görüntü (hepsi DeepCrack)

## Akış Diyagramı

```
Giriş (BGR)
    │
    ▼
[1] Gri'ye çevir
    │
    ▼
═══ DC-Kontrast Booster (yeni) ═══
[2] Auto-gamma: medyanı 151'e çek
[3] Multi-CLAHE: 3 tile boyutu (4, 8, 16) → piksel-max birleştir
[4] Unsharp mask: kenar keskinleştir (amount=0.6)
═══════════════════════════════════
    │
    ▼
[5-12] Pipeline 5 zinciri
       (bilateral + tophat + frangi + hysteresis + cleanup + dilate)
    │
    ▼
Çıkış
```

## DC-Kontrast Booster Bileşenleri — Neden?

| # | Adım | Neden? |
|---|---|---|
| **2** | **Auto-gamma (medyan → 151)** | DeepCrack'in tipik median'ı ~151. Diğer dataset/koşullar (loş, parlak, gölgeli) farklı median'a sahip. Auto-gamma görüntüyü DC istatistiklerine **çeker** → sonraki adımlar her görüntüde tutarlı çalışır. Formül: `gamma = log(target) / log(median_current)`, sonra `I_out = (I/255)^gamma · 255`. |
| **3** | **Multi-CLAHE** (tile=4, 8, 16) | Tek CLAHE: tile büyük → globalde ok ama lokalde kayar; tile küçük → lokal ok ama gürültü patlar. 3 tile boyutunun piksel-max'i her ölçekteki kontrast iyileştirmesini bir araya getirir. |
| **4** | **Unsharp mask** | Çatlak kenarını **keskinleştirir** → tophat sonrası daha güçlü yanıt. amount=0.6 (1.0 aşırı yapay sonuç verir, 0.0 etkisiz). |

## Neden P6 popüler (29 görüntü)?

DeepCrack içinde **kontrast değişkenliği** çok. P6'nın boost'u görüntüleri normalize ettiği için **çoğunlukta** P5'i geçer. P5 → P6 yükseltmesi sadece önişlemde, detection değişmedi.

## Ne zaman P5 P6'yı geçer?

Görüntü zaten yüksek kontrastlı ve median ≈ 150 ise — gamma/CLAHE yapay parlatma yapıp gürültü ekler. Bu durumda P5 doğal görüntüde daha iyi.

## Örnek

`pipeline6_stages_ornegi.png`
