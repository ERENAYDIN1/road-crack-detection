"""Her dataset için (split, sample_id, image_path, mask_path) çiftlerini üretir.

Her dataset farklı klasör yapısına sahip; loader bu farklılıkları soyutlar.
Pipeline ana koduna geri dönen şey her zaman aynı dörtlü tuple olur.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, List


@dataclass(frozen=True)
class Pair:
    split: str       # "train", "test", "val", "_all" gibi
    sample_id: str   # uzantısız taban isim (rapor / klasörlerde anahtar)
    image_path: str  # ham görüntü tam yolu
    mask_path: str   # ground-truth maske tam yolu


# ----- yardımcılar ---------------------------------------------------------

def _list_files(folder: str, exts) -> List[str]:
    """`folder` içindeki dosya isimlerini ext filtresiyle döndürür (alfabetik).

    Alt klasörlere inmez — DeepCrack'teki `silinenler/` ve `silinenler_gt/`
    klasörleri sayesinde bu davranış istediğimiz şey.
    """
    out = []
    for name in os.listdir(folder):
        full = os.path.join(folder, name)
        if not os.path.isfile(full):
            continue
        if exts is None or os.path.splitext(name)[1].lower() in exts:
            out.append(name)
    out.sort()
    return out


# ----- dataset başına iteratörler -----------------------------------------

def crackforest(root: str) -> Iterator[Pair]:
    """CrackForest: tek dizin, mask isimleri NNN_label.PNG."""
    img_dir = os.path.join(root, "datasets", "Images")
    msk_dir = os.path.join(root, "datasets", "Masks")
    for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
        stem = os.path.splitext(img_name)[0]
        # Masks/.PNG (büyük) — bazı dosya sistemlerinde duyarlı
        mask_name = f"{stem}_label.PNG"
        msk_path = os.path.join(msk_dir, mask_name)
        if not os.path.exists(msk_path):
            mask_name = f"{stem}_label.png"
            msk_path = os.path.join(msk_dir, mask_name)
            if not os.path.exists(msk_path):
                continue
        yield Pair("_all", stem, os.path.join(img_dir, img_name), msk_path)


def gaps384(root: str) -> Iterator[Pair]:
    """GAPS384: train/test/val × images/masks. mask uzantısı .png."""
    for split in ("train", "test", "val"):
        img_dir = os.path.join(root, "datasets", split, "images")
        msk_dir = os.path.join(root, "datasets", split, "masks")
        if not os.path.isdir(img_dir) or not os.path.isdir(msk_dir):
            continue
        for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
            stem = os.path.splitext(img_name)[0]
            msk_path = os.path.join(msk_dir, stem + ".png")
            if not os.path.exists(msk_path):
                continue
            yield Pair(split, stem, os.path.join(img_dir, img_name), msk_path)


def crack_segmentation_dataset(root: str) -> Iterator[Pair]:
    """CSD: train/test × images/masks. ⚠ maske uzantısı `.jpg` (JPEG sıkıştırma).

    Top-level `images/` ve `masks/` klasörleri train+test'in birleşimi olduğu
    için onları KULLANMIYORUZ — yoksa her görüntü iki kez işlenir. Yalnız
    `train/` ve `test/` ile yürürüz, böylece split bilgisi de korunur.
    """
    for split in ("train", "test"):
        img_dir = os.path.join(root, "datasets", split, "images")
        msk_dir = os.path.join(root, "datasets", split, "masks")
        if not os.path.isdir(img_dir) or not os.path.isdir(msk_dir):
            continue
        for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
            stem = os.path.splitext(img_name)[0]
            msk_path = os.path.join(msk_dir, stem + ".jpg")  # CSD'de mask .jpg
            if not os.path.exists(msk_path):
                continue
            yield Pair(split, stem, os.path.join(img_dir, img_name), msk_path)


def deepcrack(root: str) -> Iterator[Pair]:
    """DeepCrack: test_img/test_lab + train_img/train_lab. Maske .png.

    `silinenler/` ve `silinenler_gt/` alt klasörleri _list_files alt klasöre
    inmediği için otomatik atlanır.
    """
    for split, img_sub, msk_sub in (
        ("train", "train_img", "train_lab"),
        ("test",  "test_img",  "test_lab"),
    ):
        img_dir = os.path.join(root, "datasets", img_sub)
        msk_dir = os.path.join(root, "datasets", msk_sub)
        for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
            stem = os.path.splitext(img_name)[0]
            msk_path = os.path.join(msk_dir, stem + ".png")
            if not os.path.exists(msk_path):
                continue
            yield Pair(split, stem, os.path.join(img_dir, img_name), msk_path)


# ----- public registry -----------------------------------------------------

def rcd_iium(root: str) -> Iterator[Pair]:
    """RCD-IIUM (Roboflow YOLO segm): train/valid/test x images/masks.

    prep_masks.py once polygonlari rasterize eder; bu loader yalniz
    olusan `datasets/<split>/{images,masks}` yapisini okur. Boyut 640x640
    sabit. Mask .png 0/255.
    """
    for split in ("train", "valid", "test"):
        img_dir = os.path.join(root, "datasets", split, "images")
        msk_dir = os.path.join(root, "datasets", split, "masks")
        if not os.path.isdir(img_dir) or not os.path.isdir(msk_dir):
            continue
        for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
            stem = os.path.splitext(img_name)[0]
            msk_path = os.path.join(msk_dir, stem + ".png")
            if not os.path.exists(msk_path):
                continue
            yield Pair(split, stem, os.path.join(img_dir, img_name), msk_path)


def crack_dataset_dl(root: str) -> Iterator[Pair]:
    """CrackDataset_DL_HY-master SematicSeg_Dataset alt-dataseti.

    Yapi root altinda iç-içe (`CrackDataset_DL_HY-master/.../`) oldugundan
    yol uzun. BoxLevel_Detection kismi (bbox xml) bu loader'da kullanilmaz.
    """
    base = os.path.join(root, "CrackDataset_DL_HY-master",
                        "SematicSeg_Dataset")
    img_dir = os.path.join(base, "Original Image")
    msk_dir = os.path.join(base, "Labels")
    if not (os.path.isdir(img_dir) and os.path.isdir(msk_dir)):
        return
    for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
        stem = os.path.splitext(img_name)[0]
        msk_path = os.path.join(msk_dir, stem + ".png")
        if not os.path.exists(msk_path):
            continue
        yield Pair("_all", stem, os.path.join(img_dir, img_name), msk_path)


def crack500(root: str) -> Iterator[Pair]:
    """CRACK500: downloads/pavement crack datasets/CRACK500/{train,val,test}crop/

    Her klasor icinde {stem}.jpg + {stem}.png (mask) bir arada. Mask binary
    (0/255 PNG). 360x640 sabit boyut. 3792+696+2248 = ~3368 cift.

    `root` parametresi dataset klasoru (CRACK500-Pavement/) ama gercek
    veriler `downloads/pavement crack datasets/CRACK500/` altinda — burada
    da bos klasor var, sadece config.json icin.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(project_root, "downloads", "pavement crack datasets",
                        "CRACK500")
    for split, sub in (("train", "traincrop"), ("val", "valcrop"),
                       ("test", "testcrop")):
        d = os.path.join(base, sub)
        if not os.path.isdir(d):
            continue
        # Image ve mask ayni klasorde — .jpg = image, .png = mask
        for fn in _list_files(d, {".jpg"}):
            stem = os.path.splitext(fn)[0]
            msk_path = os.path.join(d, stem + ".png")
            if not os.path.exists(msk_path):
                continue
            yield Pair(split, stem, os.path.join(d, fn), msk_path)


def cracktree200(root: str) -> Iterator[Pair]:
    """CrackTree200: rgb + gt klasorleri, ayni stem .jpg ↔ .png. 206 cift."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img_dir = os.path.join(project_root, "downloads", "pavement crack datasets",
                           "cracktree200", "cracktree200rgb")
    msk_dir = os.path.join(project_root, "downloads", "pavement crack datasets",
                           "cracktree200", "cracktree200_gt")
    if not (os.path.isdir(img_dir) and os.path.isdir(msk_dir)):
        return
    for fn in _list_files(img_dir, {".jpg"}):
        stem = os.path.splitext(fn)[0]
        msk_path = os.path.join(msk_dir, stem + ".png")
        if not os.path.exists(msk_path):
            continue
        yield Pair("_all", stem, os.path.join(img_dir, fn), msk_path)


def ael(root: str) -> Iterator[Pair]:
    """AEL (Aigle-RN + ESAR + LCMS): 58 cift.

    prep adimi (root altinda) ile mask'ler INVERT edilip
    `datasets/<split>/{images,masks}/` yapisina kopyalandi (255=crack
    standardina cevirildi). 3 alt kaynak split olarak kullanilir.
    """
    for split in ("AIGLE_RN", "ESAR", "LCMS"):
        img_dir = os.path.join(root, "datasets", split, "images")
        msk_dir = os.path.join(root, "datasets", split, "masks")
        if not (os.path.isdir(img_dir) and os.path.isdir(msk_dir)):
            continue
        for img_name in _list_files(img_dir, {".jpg", ".png"}):
            stem = os.path.splitext(img_name)[0]
            msk_path = os.path.join(msk_dir, stem + ".png")
            if not os.path.exists(msk_path):
                continue
            yield Pair(split, stem, os.path.join(img_dir, img_name), msk_path)


def custom_data(root: str) -> Iterator[Pair]:
    """data/ klasörü: images/*.jpg + ground_truth/<stem>.png."""
    img_dir = os.path.join(root, "images")
    msk_dir = os.path.join(root, "ground_truth")
    for img_name in _list_files(img_dir, {".jpg", ".jpeg"}):
        stem = os.path.splitext(img_name)[0]
        msk_path = os.path.join(msk_dir, stem + ".png")
        if not os.path.exists(msk_path):
            continue
        yield Pair("_all", stem, os.path.join(img_dir, img_name), msk_path)


LOADERS = {
    "data": custom_data,
    "CrackForest": crackforest,
    "CrackForest-dataset-master": crackforest,  # orijinal Cui 2015 release; prep_masks.py uretilen `datasets/{Images,Masks}` ile ayni yapida
    "GAPS384": gaps384,
    "Crack-Segmentation-Dataset": crack_segmentation_dataset,
    "DeepCrack": deepcrack,
    "RCD-IIUM-20260511T071920Z-3-001": rcd_iium,
    "CrackDataset_DL_HY-master": crack_dataset_dl,
    "CRACK500-Pavement": crack500,
    "CrackTree200": cracktree200,
    "AEL": ael,
}


def load_pairs(dataset_name: str, root: str) -> List[Pair]:
    if dataset_name not in LOADERS:
        raise ValueError(f"Bilinmeyen dataset: {dataset_name}. "
                         f"Mevcutlar: {list(LOADERS)}")
    return list(LOADERS[dataset_name](root))
