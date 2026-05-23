"""Klasik IP işlem zinciri: ön-işleme → eşikleme → son-işleme.

Her adım deterministiktir; öğrenme yoktur. PDF zorunluluklarına uygun.

Iki varyant var:
  - pipeline1 (`run_pipeline`):       tek ölçek black-tophat → eşikleme.
  - pipeline2 (`run_pipeline_v2`):    multi-ölçek black-tophat ile Frangi
    ridge filtresinin birleşimi → eşikleme. Recall'u artırmak için.
Her ikisi de deterministiktir, öğrenme içermez.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import cv2
import numpy as np
from skimage.filters import frangi as _frangi


@dataclass
class PipelineParams:
    # CLAHE (lokal kontrast — asfaltta aydınlatma değişimini bastırır)
    clahe_clip_limit: float = 3.0
    clahe_tile: int = 8

    # Gauss bulanık (yüksek frekans gürültüyü temizler — ince çatlağı korur)
    blur_ksize: int = 5

    # Black-tophat: koyu ince yapıyı (çatlak) açık arka plandan ayrıştıran
    # klasik morfolojik filtre. Kernel boyutu ~ en kalın çatlak genişliği.
    tophat_ksize: int = 15

    # Eşikleme: "otsu" | "adaptive" | "fixed" | "percentile"
    # percentile: tophat'in en üst X yüzdeliğini foreground sayar — gürültüye
    # daha dirençli, asfaltta klasik tercih.
    threshold: str = "percentile"
    adaptive_block: int = 31    # tek sayı olmalı
    adaptive_C: int = -5        # ortalamadan ne kadar düşükse foreground
    fixed_thresh: int = 30
    percentile_top: float = 1.5  # üst yüzde — küçük=tutucu, büyük=permissive

    # Son-işleme morfolojisi
    morph_open_ksize: int = 3   # küçük gürültüyü siler
    morph_close_ksize: int = 3  # kırık kenarları bağlar

    # Bağlı bileşen filtresi (piksel) — küçük gürültü adacıklarını eler
    min_component_area: int = 150

    # Maske binarize eşiği (CSD'de mask jpg sıkıştırılmış)
    mask_binarize_thresh: int = 127

    # ===== pipeline2 (multi-ölçek + Frangi) parametreleri =====
    # Multi-ölçek black-tophat: birkaç kernel boyutunda tophat alıp piksel
    # bazlı maksimumu birleştirir. Asfalttaki ince + kalın çatlakları tek
    # tek değil topluca yakalar.
    multi_tophat_ksizes: tuple = (7, 13, 21)
    # Frangi vesselness filtresi: çizgi-benzeri (ridge) yapıları çıkarır.
    # asfalt çatlakları doğal olarak ridge yapısındadır → recall arttırır.
    frangi_sigmas: tuple = (1.0, 2.0, 3.0)   # ölçek aralığı (px yarı-genişlik)
    frangi_alpha: float = 0.5
    frangi_beta:  float = 0.5
    # tophat ile frangi response'unu birleştirme ağırlığı: 0=sadece tophat,
    # 1=sadece frangi. 0.5 yarı-yarıya.
    fusion_alpha: float = 0.5
    # Pipeline2 için ayrı eşikleme yöntemi (frangi response bimodal,
    # Otsu doğal seçim).
    threshold_v2: str = "otsu"

    # ===== pipeline3 (yönlü çoklu-ölçek tophat) parametreleri =====
    directional_lengths: tuple = (9, 17)         # çizgi SE uzunlukları
    directional_angles: tuple = (0, 45, 90, 135) # açılar (derece)

    # ===== pipeline4 (pipeline2 + post-dilation) parametreleri =====
    # Dilation iterasyon sayısı: pipeline'ın underdetect (recall < precision)
    # eğilimini telafi eder. Tahmini centerline doğru ama dar olduğunda
    # GT genişliğine yakınlaştırır → IoU yükselir.
    post_dilate_iter: int = 1

    # ===== pipeline5 (histeresis-bagli, recall-odakli) parametreleri =====
    # Histeresis cift esik: top tophat-fusion yanitinda iki yuzdelik kesim.
    # high_pct  = guvenli tohum (kucuk, ornek 0.5-2.0)
    # low_pct   = aday set (buyuk, ornek 5-15) — 8-conn ile tohuma bagli
    # olanlar kurtarilir, izole gurultu elenir. Canny ruhuyla ama tophat
    # yanitinda. Recall'u yukseltirken false-positive patlamasini onler.
    hysteresis_high_pct: float = 1.0
    hysteresis_low_pct:  float = 6.0
    # Bilateral filter: kenar-koruyan smooth; Gauss'a kiyasla catlak kenarini
    # silmez. d=9, sigmaColor=sigmaSpace=50 asfalt icin makul varsayilan.
    bilateral_d: int = 9
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    # Histeresis sonrasi kapama kerneli — kirik catlaklari baglar.
    hyst_close_ksize: int = 5
    # Pipeline5 icin ayri (genellikle daha dusuk) min component area.
    hyst_min_component_area: int = 20
    # Post-dilate iter: GT genisligine olceklenmis. ~yari-genislik kadar.
    hyst_post_dilate_iter: int = 2

    # ===== pipeline6 (DeepCrack-benzeri kontrast-booster + pipeline5) =====
    # Asfalt-catlak kontrasti dusuk datasetlerde (CF, GAPS, CD_DL) gri
    # seviyeyi normalize edip pipeline5'i besler. Adimlar:
    #   1) auto-gamma: medianı `dc_target_mean`e cek (DeepCrack ~151)
    #   2) multi-olcek CLAHE: 3 farkli tile boyutu, piksel max birlestir
    #   3) unsharp masking: catlak kenarini keskinlestir
    dc_target_mean: float = 150.0
    dc_clahe_tiles: tuple = (4, 8, 16)
    dc_clahe_clip: float = 3.0
    dc_unsharp_ksize: int = 5
    dc_unsharp_amount: float = 0.6

    # ===== pipeline10 (dataset-spesifik recipe + SABIT DC-pipeline) =====
    # `preprocess_recipe`: her dataset'in kendi config.json'unda tanimli,
    # adim listesi (list of dict). Pipeline10 once bu recipe'i uygular,
    # sonra SABIT DeepCrack-config'i ile detection yapar. Pipeline'in
    # detection parametreleri *asla* degismez — sadece girdi degisir.
    preprocess_recipe: tuple = ()
    # `input_scale`: image ve mask'i pipeline'a vermeden once orantili
    # buyut/kucult. Catlak genisligi DeepCrack referansiyla (5 px) eslemek
    # icin: scale = 5.0 / dataset_GT_width. Ornek: CrackTree200 (1.9 px)
    # icin scale=2.5 → catlak 4.7 px olur, pipeline tophat 9-15-23 yakalar.
    # 1.0 = kapali (default).
    input_scale: float = 1.0


# ---- adım adım işlemler ---------------------------------------------------

def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def apply_clahe(gray: np.ndarray, clip: float, tile: int) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def gaussian(gray: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return gray
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def black_tophat(gray: np.ndarray, ksize: int) -> np.ndarray:
    """Çatlak gibi koyu ince yapıları öne çıkarır.

    Black-tophat = closing(I) - I. Açık arka planda koyu ayrıntılar pozitif
    değer alır. Asfaltta klasik bir tercih.
    """
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern)


def threshold(gray: np.ndarray, p: PipelineParams) -> np.ndarray:
    """Tek kanal grayscale → 0/255 binary."""
    if p.threshold == "otsu":
        _, bw = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw
    if p.threshold == "adaptive":
        block = p.adaptive_block | 1   # tek sayı garantisi
        # Black-tophat sonrası "yüksek değer = çatlak" olduğu için
        # adaptif eşiklemede THRESH_BINARY (foreground = yüksek olan).
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block, p.adaptive_C,
        )
    if p.threshold == "fixed":
        _, bw = cv2.threshold(gray, p.fixed_thresh, 255, cv2.THRESH_BINARY)
        return bw
    if p.threshold == "percentile":
        # Yalnız > 0 değerler arasından kesim noktası — siyah arka planı katma.
        nz = gray[gray > 0]
        if nz.size == 0:
            return np.zeros_like(gray)
        cutoff = np.percentile(nz, 100.0 - p.percentile_top)
        bw = (gray >= cutoff).astype(np.uint8) * 255
        return bw
    raise ValueError(f"Bilinmeyen threshold: {p.threshold}")


def cleanup(bw: np.ndarray, p: PipelineParams) -> np.ndarray:
    """Açma/Kapama + minimum bileşen alanı filtresi."""
    if p.morph_open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (p.morph_open_ksize, p.morph_open_ksize))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    if p.morph_close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (p.morph_close_ksize, p.morph_close_ksize))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    if p.min_component_area > 0:
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
        keep = np.zeros_like(bw)
        # 0 arka plan
        for i in range(1, n_lbl):
            if stats[i, cv2.CC_STAT_AREA] >= p.min_component_area:
                keep[lbl == i] = 255
        bw = keep
    return bw


# ---- uçtan-uca tek görüntü ------------------------------------------------

@dataclass
class Stages:
    """Hata ayıklama / görsel rapor için ara çıktıların kaydı."""
    gray: np.ndarray
    clahe: np.ndarray
    blurred: np.ndarray
    tophat: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline(image_bgr: np.ndarray, p: PipelineParams) -> Stages:
    g = to_gray(image_bgr)
    c = apply_clahe(g, p.clahe_clip_limit, p.clahe_tile)
    b = gaussian(c, p.blur_ksize)
    t = black_tophat(b, p.tophat_ksize)
    raw = threshold(t, p)
    fin = cleanup(raw, p)
    return Stages(gray=g, clahe=c, blurred=b, tophat=t,
                  binary_raw=raw, final=fin)


# ---- pipeline2 — multi-ölçek + Frangi -----------------------------------

def multi_tophat(gray: np.ndarray, ksizes) -> np.ndarray:
    """Birkaç kernel boyutunda black-tophat alıp piksel bazlı max birleştirir.

    Tek tek kernel ile yakalanamayan dar ve geniş çatlakları aynı çıkışta
    toplamayı amaçlar. Sonuç hala 0..255 uint8 (normalize edilir).
    """
    acc = np.zeros_like(gray, dtype=np.uint16)
    for k in ksizes:
        kk = int(k)
        if kk < 3:
            continue
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
        th = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern)
        np.maximum(acc, th, out=acc)
    out = np.clip(acc, 0, 255).astype(np.uint8)
    return out


def frangi_response(gray: np.ndarray, sigmas, alpha: float,
                    beta: float) -> np.ndarray:
    """Frangi vesselness — ince çizgi-benzeri yapıları öne çıkarır.

    skimage'in frangi'si 0..1 arası float döndürür; black_ridges=True
    ile koyu ridge'leri (asfalt çatlağı) yakalar. Sonucu 0..255 uint8'e
    normalize ederek tophat ile aynı eksene oturturuz.
    """
    f = _frangi(gray.astype(np.float32) / 255.0,
                sigmas=sigmas, alpha=alpha, beta=beta,
                black_ridges=True)
    if f.max() > 0:
        f = f / f.max()
    return (f * 255.0).astype(np.uint8)


def fuse(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """İki uint8 yanıtı ağırlıklı topla, 0..255 sınırla."""
    out = (1.0 - alpha) * a.astype(np.float32) + alpha * b.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---- pipeline3 — directional multi-scale tophat -------------------------

def _line_se(length: int, angle_deg: float) -> np.ndarray:
    """Verilen açıyla döndürülmüş çizgi (1×L) yapısal element üretir.

    Çizgi merkezde olan, sıfırlarla çevrili kare bir matriste döner. Bu
    asfalt çatlağı gibi yönlü ince yapıları hedef alan klasik SE'dir.
    """
    if length < 3:
        length = 3
    if length % 2 == 0:
        length += 1
    side = length
    se = np.zeros((side, side), dtype=np.uint8)
    se[side // 2, :] = 1                                     # yatay çizgi
    M = cv2.getRotationMatrix2D((side / 2 - 0.5, side / 2 - 0.5),
                                angle_deg, 1.0)
    se = cv2.warpAffine(se, M, (side, side),
                         flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=0)
    return se.astype(np.uint8)


def directional_tophat(gray: np.ndarray, lengths, angles) -> np.ndarray:
    """Birden çok yönde × birden çok ölçekte black-tophat alıp piksel-max.

    Yatay/diyagonal/dikey kernel'lerin maksimumu alındığı için her yönde
    uzanan çatlak yakalanır; doku gravel benekleri (yuvarlak) bastırılır.
    """
    acc = np.zeros_like(gray, dtype=np.uint16)
    for L in lengths:
        for a in angles:
            se = _line_se(int(L), float(a))
            th = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)
            np.maximum(acc, th, out=acc)
    return np.clip(acc, 0, 255).astype(np.uint8)


@dataclass
class StagesV3:
    gray: np.ndarray
    clahe: np.ndarray
    blurred: np.ndarray
    dir_tophat: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline_v4(image_bgr: np.ndarray, p: PipelineParams):
    """Pipeline4 — pipeline2 + son aşama dilation.

    Tanı analizi: 0.50-0.70 IoU bandındaki görüntülerin %68'inde
    precision > recall yani pipeline çatlağı buluyor ama dar tahmin
    ediyor. Tahmin maskesini birkaç piksel genişletmek IoU'yu
    yükseltir. Dilation deterministik, ekstra parametre yok.

    Aynı pipeline2 yapısını kullanır, son adımda morfolojik dilation
    eklenir. Dataset başına `post_dilate_iter` config'le ayarlanır.
    """
    s = run_pipeline_v2(image_bgr, p)
    if p.post_dilate_iter > 0:
        # 3x3 elips kernel ile birkaç iter dilate — çatlağı doğal yönlerde
        # genişletir, kare kernel'in keskin köşelerini önler.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        s.final = cv2.dilate(s.final, k, iterations=int(p.post_dilate_iter))
    return s


def run_pipeline_v3(image_bgr: np.ndarray, p: PipelineParams) -> StagesV3:
    """Pipeline3 — Yönlü çoklu-ölçek black-tophat + Otsu.

    Pipeline1 dairesel SE ile tüm koyu yapıları hedef alır → asfalt
    gravel benekleri de yanıt verir. Pipeline3 çizgi formunda yönlü SE
    kullanır → yalnız uzanan koyu yapılar (çatlak) yanıt verir.

    4 açı (0°, 45°, 90°, 135°) × 2 ölçek (9, 17) = 8 tophat tepkisi
    piksel bazlı max ile birleşir. Otsu otomatik eşik.
    """
    g = to_gray(image_bgr)
    c = apply_clahe(g, p.clahe_clip_limit, p.clahe_tile)
    # Median blur asfalt gravel speckle'ını Gaussian'dan iyi temizler
    bk = max(3, p.blur_ksize | 1)
    b = cv2.medianBlur(c, bk)
    dt = directional_tophat(b, p.directional_lengths, p.directional_angles)
    # Eşikleme config'ten gelen yöntemle (genelde percentile, datasete
    # göre tunelanmış; Otsu yönlü tophat'in geniş yanıt alanında çok
    # permissive olur, percentile dataset GT yoğunluğuna göre seçili).
    raw = threshold(dt, p)
    fin = cleanup(raw, p)
    return StagesV3(gray=g, clahe=c, blurred=b, dir_tophat=dt,
                    binary_raw=raw, final=fin)


@dataclass
class StagesV2:
    gray: np.ndarray
    clahe: np.ndarray
    blurred: np.ndarray
    tophat: np.ndarray         # multi-ölçek tophat
    frangi: np.ndarray         # vesselness yanıtı (uint8)
    fused: np.ndarray          # tophat ⊕ frangi
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline_v2(image_bgr: np.ndarray, p: PipelineParams) -> StagesV2:
    """Pipeline2 — Multi-ölçek black-tophat + Frangi destek katkısı.

    Pipeline1'in zayıf yanı tek bir tophat kernel boyutu (örn. 15) seçmek:
    daha ince çatlaklar yumuşatılır, daha kalın olanlar ortadan kesilir.
    Pipeline2 üç farklı kernel boyutunda tophat alır ve piksel bazlı
    maksimum ile birleştirir → her boyut çatlağa karşılık gelen yanıt
    aynı haritada birikir. Frangi vesselness yanıtı ek bir "ridge skoru"
    sağlar; yumuşak bir destek katkısı (alpha=0.3) olarak eklenir →
    izole tekstür gürültüsü iptal edilir, gerçek ridge'ler güçlenir.

    Eşikleme + son-işleme pipeline1 ile aynı (adil karşılaştırma için).
    """
    g = to_gray(image_bgr)
    c = apply_clahe(g, p.clahe_clip_limit, p.clahe_tile)
    b = gaussian(c, p.blur_ksize)
    th = multi_tophat(b, p.multi_tophat_ksizes)
    fr = frangi_response(b, p.frangi_sigmas, p.frangi_alpha, p.frangi_beta)
    # Yumuşak fusion: tophat ana sinyal, Frangi destekleyici.
    # fusion_alpha=0 → saf multi-tophat,
    # fusion_alpha=1 → saf Frangi (önceki denemede çok kısıtlayıcı çıkmıştı)
    th_f = th.astype(np.float32)
    fr_f = fr.astype(np.float32)
    fused_f = (1.0 - p.fusion_alpha) * th_f + p.fusion_alpha * fr_f
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)
    raw = threshold(fu, p)
    fin = cleanup(raw, p)
    return StagesV2(gray=g, clahe=c, blurred=b, tophat=th, frangi=fr,
                    fused=fu, binary_raw=raw, final=fin)


# ---- pipeline5 — histeresis-bagli multi-olcek + Frangi ------------------

def hysteresis_threshold(response: np.ndarray, high_pct: float,
                         low_pct: float) -> np.ndarray:
    """Iki-esik histeresis: tohum + bagli aday.

    1) `response` (0..255) icindeki sifir olmayan piksellerden iki yuzde
       kesimi hesapla:
         hi = (100 - high_pct) yuzdeligi  -> sert tohum
         lo = (100 - low_pct)  yuzdeligi  -> gevsek aday
       (high_pct < low_pct olmalidir; yani hi > lo.)
    2) `candidate = response >= lo` ve `strong = response >= hi`.
    3) 8-baglantili etiketle candidate'i; herhangi bir strong piksele
       deyen butun komponentleri tut. Izole zayif sinyaller elenir,
       gercek catlagin kirik ucu kurtarilir.

    Canny'deki histeresis ile ayni mantik, ama burada Canny'nin kenar
    haritasi yerine tophat-fusion sinyali uzerinde.
    """
    nz = response[response > 0]
    if nz.size == 0:
        return np.zeros_like(response, dtype=np.uint8)
    hi_v = float(np.percentile(nz, 100.0 - high_pct))
    lo_v = float(np.percentile(nz, 100.0 - low_pct))
    if hi_v < lo_v:
        hi_v = lo_v
    candidate = (response >= lo_v).astype(np.uint8)
    strong = response >= hi_v
    if not strong.any():
        return np.zeros_like(response, dtype=np.uint8)
    n_lbl, lbl = cv2.connectedComponents(candidate, connectivity=8)
    # strong piksellerin bulundugu etiketler — tohum tasiyan komponentler
    keep = np.unique(lbl[strong])
    keep = keep[keep != 0]
    if keep.size == 0:
        return np.zeros_like(response, dtype=np.uint8)
    mask = np.isin(lbl, keep)
    return (mask.astype(np.uint8)) * 255


@dataclass
class StagesV5:
    gray: np.ndarray
    clahe: np.ndarray
    smooth: np.ndarray      # bilateral cikti
    tophat: np.ndarray
    frangi: np.ndarray
    fused: np.ndarray
    binary_raw: np.ndarray  # histeresis sonrasi (cleanup oncesi)
    final: np.ndarray


def run_pipeline_v5(image_bgr: np.ndarray, p: PipelineParams) -> StagesV5:
    """Pipeline5 — histeresis-bagli multi-olcek tophat + Frangi.

    Tanim: pipeline4 cok dusuk recall verdi (CF/GAPS'te pred/GT orani
    %2-6). Sebep: tek esikleme + agresif min_component_area, zayif sinyal
    parcalarini gurultu sayip eliyor. Bu surum:

      - Bilateral filter (Gauss yerine) kenar-koruyarak temizler
      - Multi-tophat + Frangi fusion 0.5 agirlikla
      - Histeresis ciftesik: tohuma bagli zayif catlak parcalari korunur
      - Daha dusuk min_component_area (histeresis zaten gurultuyu filtreliyor)
      - GT genisligine olceklenmis post-dilation

    Hedef: ortak (DeepCrack+GAPS+CrackForest) IoU artisi.
    """
    g = to_gray(image_bgr)
    c = apply_clahe(g, p.clahe_clip_limit, p.clahe_tile)
    # Bilateral d>0 ise diameter belirler; aksi halde sigmaSpace'e duser.
    bf = cv2.bilateralFilter(c, p.bilateral_d,
                             p.bilateral_sigma_color,
                             p.bilateral_sigma_space)
    th = multi_tophat(bf, p.multi_tophat_ksizes)
    fr = frangi_response(bf, p.frangi_sigmas, p.frangi_alpha, p.frangi_beta)
    # Fusion: pipeline2'deki gibi fusion_alpha ile (config'te 0.5'e cekildi)
    fused_f = (1.0 - p.fusion_alpha) * th.astype(np.float32) + \
              p.fusion_alpha * fr.astype(np.float32)
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)
    raw = hysteresis_threshold(fu, p.hysteresis_high_pct,
                                p.hysteresis_low_pct)
    # Cleanup: ufak open + buyuk close + DUSUK min area
    bw = raw
    if p.morph_open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (p.morph_open_ksize, p.morph_open_ksize))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    ck = max(3, int(p.hyst_close_ksize) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    if p.hyst_min_component_area > 0:
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
        keep_img = np.zeros_like(bw)
        for i in range(1, n_lbl):
            if stats[i, cv2.CC_STAT_AREA] >= p.hyst_min_component_area:
                keep_img[lbl == i] = 255
        bw = keep_img
    # Post-dilate: GT yari-genisligine yaklasik kadar
    if p.hyst_post_dilate_iter > 0:
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bw = cv2.dilate(bw, kd, iterations=int(p.hyst_post_dilate_iter))
    return StagesV5(gray=g, clahe=c, smooth=bf, tophat=th, frangi=fr,
                    fused=fu, binary_raw=raw, final=bw)


# (Pipeline 5 son-dilation = 3x3 birakildi — P5 stilini bozmamak icin)


# ---- pipeline6 — DeepCrack-benzeri kontrast-booster ön-işleme ----------

def _auto_gamma(gray: np.ndarray, target_mean: float) -> np.ndarray:
    """Median'i `target_mean`e oturtacak gamma duzeltmesi.

    Standart gamma transform: `out = (in/255)^gamma * 255`.
      gamma < 1 → goruntuyu ACAR (median yukari kayar)
      gamma > 1 → goruntuyu KARARTIR (median asagi kayar)

    Cozulen denklem: `(cur/255)^gamma = target/255`
      gamma = log(target/255) / log(cur/255)

    Hedef ortalamayi 150'ye getirmek DeepCrack benzeri parlaklik yakalar
    (asfalt acik gri + catlak belirgin koyu).
    """
    import math
    cur = float(np.median(gray))
    if cur < 5.0 or cur > 250.0:
        return gray
    target = float(np.clip(target_mean, 30.0, 220.0))
    gamma = math.log(target / 255.0) / math.log(cur / 255.0)
    gamma = float(np.clip(gamma, 0.3, 3.0))
    lut = np.power(np.arange(256) / 255.0, gamma) * 255.0
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def _multi_clahe(gray: np.ndarray, tiles, clip: float) -> np.ndarray:
    """Birden cok tile boyutuyla CLAHE alip piksel-max ile birlestirir.

    Tek bir tile boyutu, ya buyuk leke + asfalt geciselemesini ya da kucuk
    catlak detayini iyi yakalar. Multi-olcek max'i her olcekten en iyiyi
    secip nihai cikiyi DeepCrack benzeri kontrastli yapar.
    """
    if not tiles:
        return gray
    accs = []
    for t in tiles:
        tt = max(2, int(t))
        c = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tt, tt))
        accs.append(c.apply(gray))
    out = accs[0]
    for a in accs[1:]:
        out = np.maximum(out, a)
    return out


def _unsharp(gray: np.ndarray, ksize: int, amount: float) -> np.ndarray:
    """Gaussian bulanigindan farkla orijinali kuvvetlendirir → kenar keskinlesir."""
    k = max(3, int(ksize) | 1)
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    out = cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def deepcrack_normalize(gray: np.ndarray, target_mean: float,
                        tiles, clip: float,
                        unsharp_ksize: int,
                        unsharp_amount: float) -> np.ndarray:
    """gamma → multi-CLAHE → unsharp zinciri. Tek-fonksiyon API."""
    g = _auto_gamma(gray, target_mean)
    g = _multi_clahe(g, tiles, clip)
    g = _unsharp(g, unsharp_ksize, unsharp_amount)
    return g


@dataclass
class StagesV6:
    gray: np.ndarray
    boosted: np.ndarray     # gamma+CLAHE+unsharp sonrasi (DeepCrack-like)
    smooth: np.ndarray      # bilateral
    tophat: np.ndarray
    frangi: np.ndarray
    fused: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline_v6(image_bgr: np.ndarray, p: PipelineParams) -> StagesV6:
    """Pipeline6 — DeepCrack-benzeri kontrast-booster + pipeline5 zinciri.

    Tani: zayif kontrastli datasetlerde (asfalt-catlak farki < 50 gri)
    pipeline5'in histeresis bile yetersiz cunku tophat yaniti zayif.
    Cozum: gri seviyeyi normalize edip catlak kenarini guclendirmek.

      gray
        ├─ auto-gamma (median → 150)
        ├─ multi-olcek CLAHE (tile=4,8,16; max)
        ├─ unsharp masking
        └─ ARTIK gri "DeepCrack benzeri": asfalt ~150, catlak belirgin

      bilateral → multi-tophat → Frangi → fusion 0.5
      → histeresis (yuksek/dusuk %)
      → close + min_area + dilate

    Hedef: GAPS/CrackForest/CrackDataset_DL'de IoU artisi; DeepCrack zaten
    iyi oldugu icin korunmali (gamma 150 hedefi DeepCrack'i de etkilemez).
    """
    g = to_gray(image_bgr)
    boosted = deepcrack_normalize(g, p.dc_target_mean,
                                  p.dc_clahe_tiles, p.dc_clahe_clip,
                                  p.dc_unsharp_ksize, p.dc_unsharp_amount)
    bf = cv2.bilateralFilter(boosted, p.bilateral_d,
                             p.bilateral_sigma_color, p.bilateral_sigma_space)
    th = multi_tophat(bf, p.multi_tophat_ksizes)
    fr = frangi_response(bf, p.frangi_sigmas, p.frangi_alpha, p.frangi_beta)
    fused_f = (1.0 - p.fusion_alpha) * th.astype(np.float32) + \
              p.fusion_alpha * fr.astype(np.float32)
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)
    raw = hysteresis_threshold(fu, p.hysteresis_high_pct, p.hysteresis_low_pct)
    bw = raw
    if p.morph_open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (p.morph_open_ksize, p.morph_open_ksize))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    ck = max(3, int(p.hyst_close_ksize) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    if p.hyst_min_component_area > 0:
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
        keep_img = np.zeros_like(bw)
        for i in range(1, n_lbl):
            if stats[i, cv2.CC_STAT_AREA] >= p.hyst_min_component_area:
                keep_img[lbl == i] = 255
        bw = keep_img
    if p.hyst_post_dilate_iter > 0:
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bw = cv2.dilate(bw, kd, iterations=int(p.hyst_post_dilate_iter))
    return StagesV6(gray=g, boosted=boosted, smooth=bf, tophat=th, frangi=fr,
                    fused=fu, binary_raw=raw, final=bw)


# ---- pipeline7 — DeepCrack-uzayına çek + DeepCrack'in pipeline'ı --------

@dataclass
class StagesV7:
    gray: np.ndarray
    boosted: np.ndarray
    blurred: np.ndarray
    tophat: np.ndarray
    frangi: np.ndarray
    fused: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


# DeepCrack istatistikleri ve DeepCrack config'i pipeline 7 icin SABIT
# referans olarak kullanilir. Mantik: butun datasetler bu uzaya cekilir
# ve ayni isleme tabidir; dataset-spesifik tunelama yok.
_DC_TARGET_MEAN     = 151.0
_DC_CLAHE_TILES     = (4, 8, 16)
_DC_CLAHE_CLIP      = 3.0
_DC_UNSHARP_KSIZE   = 5
_DC_UNSHARP_AMOUNT  = 0.6
_DC_BLUR_KSIZE      = 5
_DC_TOPHAT_KSIZES   = (9, 15, 23)
_DC_FRANGI_SIGMAS   = (1.0, 2.0)
_DC_FRANGI_ALPHA    = 0.5
_DC_FRANGI_BETA     = 0.5
_DC_FUSION_ALPHA    = 0.3       # tophat 70%, Frangi 30% (DeepCrack config'i)
_DC_PERCENTILE_TOP  = 4.0       # ust %4 (DeepCrack config'i)
_DC_OPEN_KSIZE      = 3
_DC_CLOSE_KSIZE     = 3
_DC_MIN_AREA        = 150
_DC_POST_DILATE     = 1


def run_pipeline_v7(image_bgr: np.ndarray, p: PipelineParams) -> StagesV7:
    """Pipeline7 — herhangi dataseti DeepCrack uzayina cek, DeepCrack-pipeline'ini uygula.

    Kullaniciya gore: 'ortak pipeline yapmamiza gerek yok, DeepCrack-de en
    iyi calisan pipeline'i kuralim ve diger datasetleri DeepCrack-benzeri
    hale getirip ayni pipeline'i caligstiralim.'

    Adimlar (her ne dataset olursa olsun):
      1) Gri olcege cevir
      2) DeepCrack-normalize: auto-gamma (median→151) + multi-CLAHE + unsharp
         → cikti istatistikleri (mean, std, kontrast) DeepCrack benzeri
      3) Gauss blur k=5  (DeepCrack config)
      4) Multi-tophat ksize=(9,15,23) (DeepCrack config)
      5) Frangi sigma=(1.0,2.0) (DeepCrack config)
      6) Fusion alpha=0.3
      7) Percentile threshold ust %4 (DeepCrack config)
      8) Open(3) + Close(3) + min_area=150
      9) 1 iter dilate (DeepCrack config)

    `PipelineParams` argumani kullanilmaz — pipeline7 dataset config'lerinden
    bagimsiz olarak sabit DeepCrack parametreleriyle calisir. p sadece
    interface uyumu icin tasinir (asagidaki dc_* alanlari override imkan
    saglar ama varsayilan yukaridaki sabitleri esler).
    """
    g = to_gray(image_bgr)

    # Adim 1-2: DeepCrack-normalize
    target = float(getattr(p, 'dc_target_mean', _DC_TARGET_MEAN))
    tiles  = tuple(getattr(p, 'dc_clahe_tiles', _DC_CLAHE_TILES))
    clip   = float(getattr(p, 'dc_clahe_clip', _DC_CLAHE_CLIP))
    uksize = int(getattr(p, 'dc_unsharp_ksize', _DC_UNSHARP_KSIZE))
    uamt   = float(getattr(p, 'dc_unsharp_amount', _DC_UNSHARP_AMOUNT))
    boosted = deepcrack_normalize(g, target, tiles, clip, uksize, uamt)

    # Adim 3: Gauss blur
    b = gaussian(boosted, _DC_BLUR_KSIZE)

    # Adim 4-5: Multi-tophat + Frangi
    th = multi_tophat(b, _DC_TOPHAT_KSIZES)
    fr = frangi_response(b, _DC_FRANGI_SIGMAS, _DC_FRANGI_ALPHA, _DC_FRANGI_BETA)

    # Adim 6: Fusion (DeepCrack'in fusion_alpha=0.3, yani tophat=0.7)
    fused_f = (1.0 - _DC_FUSION_ALPHA) * th.astype(np.float32) + \
              _DC_FUSION_ALPHA * fr.astype(np.float32)
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)

    # Adim 7: Percentile threshold (ust %4)
    nz = fu[fu > 0]
    if nz.size == 0:
        raw = np.zeros_like(fu)
    else:
        cutoff = float(np.percentile(nz, 100.0 - _DC_PERCENTILE_TOP))
        raw = (fu >= cutoff).astype(np.uint8) * 255

    # Adim 8: Cleanup
    bw = raw
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (_DC_OPEN_KSIZE, _DC_OPEN_KSIZE))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (_DC_CLOSE_KSIZE, _DC_CLOSE_KSIZE))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros_like(bw)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= _DC_MIN_AREA:
            keep[lbl == i] = 255
    bw = keep

    # Adim 9: Post-dilate
    if _DC_POST_DILATE > 0:
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bw = cv2.dilate(bw, kd, iterations=_DC_POST_DILATE)

    return StagesV7(gray=g, boosted=boosted, blurred=b, tophat=th, frangi=fr,
                    fused=fu, binary_raw=raw, final=bw)


# ---- pipeline8 — DeepCrack-normalize + her datasetin kendi P4 config'i --

@dataclass
class StagesV8:
    gray: np.ndarray
    boosted: np.ndarray
    blurred: np.ndarray
    tophat: np.ndarray
    frangi: np.ndarray
    fused: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline_v8(image_bgr: np.ndarray, p: PipelineParams) -> StagesV8:
    """Pipeline8 — DeepCrack-normalize + HIBRIT: ölçek dataset'ten, eşikleme DC.

    Mantik: CrackForest'in ince catlak ölçegine (2.97 px) DeepCrack'in tophat
    9-15-23'u uymaz; ama DC eşikleme/cleanup booster sonrasi optimal.
    Cozum:
      Booster (DC hedefi)   : config dc_* alanlarindan
      Tophat ölçekleri     : config multi_tophat_ksizes (catlak genisligi)
      Frangi               : config frangi_sigmas (catlak genisligi)
      Fusion alpha          : 0.3 SABIT (DeepCrack'in optimum karisimi)
      Percentile threshold  : top %4.0 SABIT (DC'nin esigi, booster sonrasi
                              homojen yanit icin uygun)
      Open/Close            : 3/3 SABIT (DC cleanup)
      Min component area    : 150 SABIT (DC noise filter)
      Post-dilate           : 1 SABIT (DC genisletme)

    DeepCrack icin: tophat=(9,15,23) + DC eşikleme → P4'le ayni cikar.
    CrackForest icin: tophat=(7,11,17) + DC eşikleme → ince catlak, DC clean.
    GAPS icin: tophat=(9,15,23) + DC eşikleme → orta catlak, DC clean.
    """
    g = to_gray(image_bgr)
    boosted = deepcrack_normalize(g, p.dc_target_mean,
                                  p.dc_clahe_tiles, p.dc_clahe_clip,
                                  p.dc_unsharp_ksize, p.dc_unsharp_amount)
    b = gaussian(boosted, p.blur_ksize)
    # Dataset-spesifik olcek (catlak genisligine uyum)
    th = multi_tophat(b, p.multi_tophat_ksizes)
    fr = frangi_response(b, p.frangi_sigmas, p.frangi_alpha, p.frangi_beta)
    # SABIT DC eşikleme + cleanup
    fused_f = 0.7 * th.astype(np.float32) + 0.3 * fr.astype(np.float32)
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)
    nz = fu[fu > 0]
    if nz.size == 0:
        raw = np.zeros_like(fu)
    else:
        cutoff = float(np.percentile(nz, 96.0))   # ust %4
        raw = (fu >= cutoff).astype(np.uint8) * 255
    bw = raw
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros_like(bw)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 150:
            keep[lbl == i] = 255
    bw = keep
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fin = cv2.dilate(bw, kd, iterations=1)
    return StagesV8(gray=g, boosted=boosted, blurred=b, tophat=th, frangi=fr,
                    fused=fu, binary_raw=raw, final=fin)


# ---- pipeline9 — Histogram matching to DeepCrack + DC-pipeline ---------

_DC_REF_CDF = None


def _load_dc_ref_cdf() -> np.ndarray:
    """DeepCrack tum-dataset birikim CDF'ini once disktan yukler (cache)."""
    global _DC_REF_CDF
    if _DC_REF_CDF is None:
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, 'deepcrack_ref_cdf.npy')
        _DC_REF_CDF = np.load(path)
    return _DC_REF_CDF


def histogram_match_to_dc(gray: np.ndarray) -> np.ndarray:
    """Goruntunun gri-seviye dagilimi DeepCrack'in tum-dataset CDF'ine esler.

    Klasik CDF matching: kaynak CDF -> hedef CDF tersinden lookup. Sonuc:
    her piksel oyle bir gri seviyeye dusurulur ki, cikis goruntusunun
    birikim dagilimi hedef ile (DeepCrack ile) ayni olur. Distribuyonun
    SEKLI de eslenir — sadece ortalama/std degil.

    Booster (gamma+CLAHE+unsharp) sadece parlakligi kaydiriyor; histogram
    matching distribusyonun tum sekliini DeepCrack'e cevirir.
    """
    src_hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    src_cdf = np.cumsum(src_hist).astype(np.float64)
    if src_cdf[-1] == 0:
        return gray
    src_cdf = src_cdf / src_cdf[-1]
    dst_cdf = _load_dc_ref_cdf()
    # Her kaynak seviyesi icin hedefte ayni CDF degerini veren seviyeyi bul
    # (np.interp ile)
    lut = np.interp(src_cdf, dst_cdf, np.arange(256)).astype(np.uint8)
    return cv2.LUT(gray, lut)


@dataclass
class StagesV9:
    gray: np.ndarray
    matched: np.ndarray     # DC-histogramina eslenmis
    blurred: np.ndarray
    tophat: np.ndarray
    frangi: np.ndarray
    fused: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline_v9(image_bgr: np.ndarray, p: PipelineParams) -> StagesV9:
    """Pipeline9 — Histogram matching to DeepCrack + DC-style detection.

    Adimlar (her dataset icin ayni):
      1) Gri olcege cevir
      2) Histogram matching: distribusyonu DeepCrack'in birikim CDF'ine esle
         → cikti distribusyonu mean~148, std~37, kontrast ~DC
      3) (Opsiyonel hafif unsharp) — kenar keskinligi
      4) DC-style detection: multi-tophat (config'ten, dataset catlak
         genisligine uygun) + Frangi + fusion 0.3 + percentile %4 + cleanup

    Kullanicinin hipotezi: 'kontrastli arka plan + net catlak DeepCrack
    benzeri olunca pipeline calisiyor'. Histogram matching bunu otomatik
    yapar. Tek shot, tunelama gerektirmez (referans DeepCrack ile sabit).
    """
    g = to_gray(image_bgr)
    matched = histogram_match_to_dc(g)
    # Hafif unsharp — distribusyon eslendi ama yerel kenar yumusatildi olabilir
    matched = _unsharp(matched, p.dc_unsharp_ksize, p.dc_unsharp_amount)
    b = gaussian(matched, p.blur_ksize)
    th = multi_tophat(b, p.multi_tophat_ksizes)
    fr = frangi_response(b, p.frangi_sigmas, p.frangi_alpha, p.frangi_beta)
    fused_f = 0.7 * th.astype(np.float32) + 0.3 * fr.astype(np.float32)
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)
    nz = fu[fu > 0]
    if nz.size == 0:
        raw = np.zeros_like(fu)
    else:
        cutoff = float(np.percentile(nz, 96.0))
        raw = (fu >= cutoff).astype(np.uint8) * 255
    bw = raw
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros_like(bw)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 150:
            keep[lbl == i] = 255
    bw = keep
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fin = cv2.dilate(bw, kd, iterations=1)
    return StagesV9(gray=g, matched=matched, blurred=b, tophat=th, frangi=fr,
                    fused=fu, binary_raw=raw, final=fin)


# ---- pipeline10 — dataset-spesifik recipe + SABIT DC-detection -----------

def _bg_subtract(gray: np.ndarray, ksize: int) -> np.ndarray:
    """Buyuk olcek Gauss ile arkaplan tahmini, sub edip yeniden normalize."""
    k = max(3, int(ksize) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    out = gray.astype(np.int16) - bg.astype(np.int16) + 128
    return np.clip(out, 0, 255).astype(np.uint8)


def _log_transform(gray: np.ndarray) -> np.ndarray:
    """log(1+I) ile dusuk-deger farklarini buyutur — cok dusuk kontrasta uygun."""
    arr = np.log1p(gray.astype(np.float32))
    arr = (arr / np.log1p(255.0)) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _contrast_stretch(gray: np.ndarray, low_pct: float = 1.0,
                      high_pct: float = 99.0) -> np.ndarray:
    """Histogramin alt low_pct%, ust high_pct% yuzdeliklerini 0-255'e ger."""
    lo = float(np.percentile(gray, low_pct))
    hi = float(np.percentile(gray, high_pct))
    if hi <= lo: return gray
    out = ((gray.astype(np.float32) - lo) / (hi - lo)) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _sharpen(gray: np.ndarray) -> np.ndarray:
    """Klasik 3x3 keskinleştirme kernel — kenar guclendirir."""
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(gray, -1, k)


def apply_recipe(gray: np.ndarray, recipe) -> np.ndarray:
    """Recipe liste-of-dict: her dict {'op': ..., diger params}.

    Desteklenen op'lar (her dataset farkli sirada/farkli adimlarla kombinler):
      'median'           : ksize  — gurultu icin
      'bilateral'        : d, sc, ss — kenar-koruyan smooth
      'gaussian'         : ksize
      'gamma'            : target — auto-gamma
      'clahe'            : clip, tiles — multi-olcek CLAHE
      'unsharp'          : amount, ksize — kenar keskinlestir
      'histogram_match_dc' (no params) — DC'nin tum-dataset CDF'ine esle
      'bg_subtract'      : ksize — buyuk olcek arkaplan cikar
      'log'              : (no params) — log(1+I) cok dusuk kontrasta
      'contrast_stretch' : low_pct, high_pct
      'sharpen'          : (no params) — 3x3 keskinlik

    Bilinmeyen op'lar atlanir (uyari basmaz). Bos recipe → identite.
    """
    out = gray
    for step in recipe:
        op = step.get('op')
        if op == 'median':
            k = max(3, int(step.get('ksize', 3)) | 1)
            out = cv2.medianBlur(out, k)
        elif op == 'bilateral':
            out = cv2.bilateralFilter(out,
                                       int(step.get('d', 7)),
                                       float(step.get('sc', 40)),
                                       float(step.get('ss', 40)))
        elif op == 'gaussian':
            k = max(3, int(step.get('ksize', 5)) | 1)
            out = cv2.GaussianBlur(out, (k, k), 0)
        elif op == 'gamma':
            out = _auto_gamma(out, float(step.get('target', 150.0)))
        elif op == 'clahe':
            tiles = tuple(step.get('tiles', (4, 8, 16)))
            out = _multi_clahe(out, tiles, float(step.get('clip', 3.0)))
        elif op == 'unsharp':
            out = _unsharp(out,
                           int(step.get('ksize', 5)),
                           float(step.get('amount', 0.5)))
        elif op == 'histogram_match_dc':
            out = histogram_match_to_dc(out)
        elif op == 'bg_subtract':
            out = _bg_subtract(out, int(step.get('ksize', 51)))
        elif op == 'log':
            out = _log_transform(out)
        elif op == 'contrast_stretch':
            out = _contrast_stretch(out,
                                    float(step.get('low_pct', 1.0)),
                                    float(step.get('high_pct', 99.0)))
        elif op == 'sharpen':
            out = _sharpen(out)
    return out


# Pipeline 10 — DeepCrack'te en iyi calsian config SABIT alinmistir.
# Detection parametreleri (multi_tophat, frangi, threshold, cleanup) hicbir
# datasette degismez. Sadece girdi recipe ile DeepCrack-uzayina cekilir.
_P10_BLUR_KSIZE      = 5
_P10_TOPHAT_KSIZES   = (9, 15, 23)
_P10_FRANGI_SIGMAS   = (1.0, 2.0)
_P10_FRANGI_ALPHA    = 0.5
_P10_FRANGI_BETA     = 0.5
_P10_FUSION_ALPHA    = 0.3
_P10_PERCENTILE_TOP  = 4.0
_P10_OPEN_KSIZE      = 3
_P10_CLOSE_KSIZE     = 3
_P10_MIN_AREA        = 150
_P10_POST_DILATE     = 1


@dataclass
class StagesV10:
    gray: np.ndarray
    preprocessed: np.ndarray   # recipe sonrasi
    blurred: np.ndarray
    tophat: np.ndarray
    frangi: np.ndarray
    fused: np.ndarray
    binary_raw: np.ndarray
    final: np.ndarray


def run_pipeline_v10(image_bgr: np.ndarray, p: PipelineParams) -> StagesV10:
    """Pipeline10 — dataset-spesifik preprocessing recipe + SABIT DC detection.

    [Input image]
       ↓ to_gray
       ↓ apply_recipe(p.preprocess_recipe)   <— DATASETE OZEL ADIMLAR
       ↓ Gauss blur (5)            ─┐
       ↓ multi-tophat (9,15,23)    │
       ↓ Frangi (1,2)              │ SABIT DC-detection,
       ↓ fusion alpha=0.3          │ hicbir parametre degismez
       ↓ percentile top %4         │
       ↓ open(3)+close(3)+min(150) │
       ↓ dilate(1)                 ─┘
    [Output mask]

    Her dataset config.json'unda 'preprocess_recipe' alaninda kendine ozel
    adim listesi tanimlar. Pipeline butun datasetlerde ayni davranir.
    """
    g = to_gray(image_bgr)
    pre = apply_recipe(g, p.preprocess_recipe)
    b = gaussian(pre, _P10_BLUR_KSIZE)
    th = multi_tophat(b, _P10_TOPHAT_KSIZES)
    fr = frangi_response(b, _P10_FRANGI_SIGMAS,
                         _P10_FRANGI_ALPHA, _P10_FRANGI_BETA)
    fused_f = (1.0 - _P10_FUSION_ALPHA) * th.astype(np.float32) + \
              _P10_FUSION_ALPHA * fr.astype(np.float32)
    fu = np.clip(fused_f, 0, 255).astype(np.uint8)
    nz = fu[fu > 0]
    if nz.size == 0:
        raw = np.zeros_like(fu)
    else:
        cutoff = float(np.percentile(nz, 100.0 - _P10_PERCENTILE_TOP))
        raw = (fu >= cutoff).astype(np.uint8) * 255
    bw = raw
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (_P10_OPEN_KSIZE, _P10_OPEN_KSIZE))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (_P10_CLOSE_KSIZE, _P10_CLOSE_KSIZE))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros_like(bw)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= _P10_MIN_AREA:
            keep[lbl == i] = 255
    bw = keep
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fin = cv2.dilate(bw, kd, iterations=_P10_POST_DILATE)
    return StagesV10(gray=g, preprocessed=pre, blurred=b, tophat=th, frangi=fr,
                     fused=fu, binary_raw=raw, final=fin)


def binarize_mask(mask_gray: np.ndarray, thresh: int = 127) -> np.ndarray:
    """GT'yi 0/255 binary'e indirger. CSD'nin JPEG sıkıştırılmış maskelerinde
    de doğru sonuç verir."""
    if mask_gray.ndim == 3:
        mask_gray = cv2.cvtColor(mask_gray, cv2.COLOR_BGR2GRAY)
    return ((mask_gray > thresh).astype(np.uint8)) * 255
