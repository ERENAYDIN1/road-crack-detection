"""Asfalt catlagi segmentasyonu — klasik IP pipeline.

Kullanim:
    python crack_pipeline.py --dataset DeepCrack
    python crack_pipeline.py --dataset CrackForest
    python crack_pipeline.py --dataset GAPS384
    python crack_pipeline.py --dataset Crack-Segmentation-Dataset

Cikti her dataset'in kendi klasorunde:
    <Dataset>/results/<split>/01_preprocess/...
    <Dataset>/results/<split>/02_segmentation/...
    <Dataset>/results/<split>/03_overlay/...
    <Dataset>/results/<split>/04_comparison/...
    <Dataset>/results/metrics_per_image.csv
    <Dataset>/results/metrics_summary.txt
    <Dataset>/results/param_study/...
    <Dataset>/results/successes/  failures/  (karma dataset icin)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, List

import cv2
import numpy as np
from tqdm import tqdm

from pipeline.loaders import LOADERS, Pair, load_pairs
from pipeline.metrics import compute_metrics, summarize
from pipeline.process import (PipelineParams, binarize_mask, run_pipeline,
                              run_pipeline_v2, run_pipeline_v3,
                              run_pipeline_v4, run_pipeline_v5,
                              run_pipeline_v6, run_pipeline_v7,
                              run_pipeline_v8, run_pipeline_v9,
                              run_pipeline_v10)
from pipeline.viz import comparison_panel, overlay, stages_panel


# ------------------------------------------------------------------
# yardimcilar
# ------------------------------------------------------------------

def _ensure(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _imread(path: str) -> np.ndarray:
    """cv2.imread Türkçe/uzun yolla bazen başarısız — np ile yedek oku."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def _imread_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img


def _imwrite(path: str, img: np.ndarray) -> None:
    """cv2.imwrite Türkçe yolla bazen başarısız — encode ile yedek yaz."""
    ok = cv2.imwrite(path, img)
    if not ok:
        ext = os.path.splitext(path)[1] or ".png"
        ok2, buf = cv2.imencode(ext, img)
        if ok2:
            buf.tofile(path)


def _load_config(dataset_root: str) -> Dict:
    cfg_path = os.path.join(dataset_root, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _params_from_cfg(cfg: Dict) -> PipelineParams:
    return PipelineParams(**cfg["pipeline"])


# ------------------------------------------------------------------
# tek görüntü işleme
# ------------------------------------------------------------------

def process_one(pair: Pair, params: PipelineParams,
                results_root: str, save_stages: bool,
                variant: str = "pipeline1") -> Dict:
    img = _imread(pair.image_path)
    msk = _imread_gray(pair.mask_path)
    if img is None or msk is None:
        return {"sample_id": pair.sample_id, "split": pair.split,
                "error": "read_failed"}

    # Eger img ve mask boyutu farkliysa GT'yi img'e hizala (CSD'de hep esit
    # ama guvenlik icin).
    if img.shape[:2] != msk.shape[:2]:
        msk = cv2.resize(msk, (img.shape[1], img.shape[0]),
                         interpolation=cv2.INTER_NEAREST)

    # Dataset-spesifik input scaling — pipeline 10 icin (catlak genisligini
    # DeepCrack 5 px referansiyla esle). Image ve mask birlikte resize edilir,
    # IoU yeni boyutta hesaplanir (oran korunur).
    scale = float(getattr(params, "input_scale", 1.0))
    if abs(scale - 1.0) > 1e-3 and scale > 0.0:
        h, w = img.shape[:2]
        nh, nw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_NEAREST)

    gt_bin = binarize_mask(msk, params.mask_binarize_thresh)
    if variant == "pipeline2":
        stages = run_pipeline_v2(img, params)
    elif variant == "pipeline3":
        stages = run_pipeline_v3(img, params)
    elif variant == "pipeline4":
        stages = run_pipeline_v4(img, params)
    elif variant == "pipeline5":
        stages = run_pipeline_v5(img, params)
    elif variant == "pipeline6":
        stages = run_pipeline_v6(img, params)
    elif variant == "pipeline7":
        stages = run_pipeline_v7(img, params)
    elif variant == "pipeline8":
        stages = run_pipeline_v8(img, params)
    elif variant == "pipeline9":
        stages = run_pipeline_v9(img, params)
    elif variant == "pipeline10":
        stages = run_pipeline_v10(img, params)
    else:
        stages = run_pipeline(img, params)
    pred = stages.final

    metrics = compute_metrics(pred, gt_bin)

    split_root = _ensure(os.path.join(results_root, pair.split))
    pre_dir   = _ensure(os.path.join(split_root, "01_preprocess"))
    seg_dir   = _ensure(os.path.join(split_root, "02_segmentation"))
    over_dir  = _ensure(os.path.join(split_root, "03_overlay"))
    comp_dir  = _ensure(os.path.join(split_root, "04_comparison"))

    # Cikti dosyalari (sample_id taban isim)
    sid = pair.sample_id
    if save_stages:
        _imwrite(os.path.join(pre_dir, f"{sid}_stages.png"),
                 stages_panel(stages, title=f"{pair.split}/{sid}"))
    _imwrite(os.path.join(seg_dir, f"{sid}.png"), pred)
    _imwrite(os.path.join(over_dir, f"{sid}.png"),
             overlay(img, pred, color=(0, 0, 255), alpha=0.55))
    _imwrite(os.path.join(comp_dir, f"{sid}.png"),
             comparison_panel(img, gt_bin, pred, metrics,
                              title=f"{pair.split}/{sid}"))

    return {
        "sample_id": sid,
        "split": pair.split,
        "image": os.path.relpath(pair.image_path),
        "mask":  os.path.relpath(pair.mask_path),
        **metrics,
    }


# ------------------------------------------------------------------
# parametre çalışması (PDF zorunluluğu: ≥2 alternatif)
# ------------------------------------------------------------------

def parameter_study(pairs: List[Pair], base: PipelineParams,
                    out_dir: str, n_samples: int) -> None:
    """Birkac ornek goruntude alternatif parametreleri yan yana karsilastirir.

    1) Esikleme: Otsu vs Adaptive Gaussian
    2) Top-hat kernel: 9 vs 15 vs 25
    """
    _ensure(out_dir)
    if not pairs:
        return
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pairs), size=min(n_samples, len(pairs)), replace=False)

    threshold_variants = [("otsu", {}), ("adaptive", {}), ("percentile", {})]
    tophat_variants    = [9, 15, 25]

    csv_rows = []
    for i in idx:
        pair = pairs[int(i)]
        img = _imread(pair.image_path)
        msk = _imread_gray(pair.mask_path)
        if img is None or msk is None:
            continue
        gt_bin = binarize_mask(msk, base.mask_binarize_thresh)

        # 1) threshold karsilastirmasi
        cells = []
        for t_name, _ in threshold_variants:
            p = PipelineParams(**asdict(base))
            p.threshold = t_name
            stages = run_pipeline(img, p)
            m = compute_metrics(stages.final, gt_bin)
            csv_rows.append({"sample": pair.sample_id, "study": "threshold",
                             "variant": t_name, **m})
            from pipeline.viz import _label, _to_bgr  # type: ignore
            cell = _label(_to_bgr(stages.final),
                          f"thr={t_name} F1={m['f1']:.2f}")
            cells.append(cell)
        from pipeline.viz import _label, _to_bgr  # type: ignore
        gt_cell = _label(_to_bgr(gt_bin), "GT")
        img_cell = _label(img, "Orijinal")
        panel = np.hstack([img_cell, gt_cell] + cells)
        _imwrite(os.path.join(out_dir, f"{pair.sample_id}_threshold.png"),
                 panel)

        # 2) top-hat kernel boyutu karsilastirmasi
        cells = []
        for k in tophat_variants:
            p = PipelineParams(**asdict(base))
            p.tophat_ksize = k
            stages = run_pipeline(img, p)
            m = compute_metrics(stages.final, gt_bin)
            csv_rows.append({"sample": pair.sample_id, "study": "tophat_ksize",
                             "variant": str(k), **m})
            cell = _label(_to_bgr(stages.final),
                          f"tophat={k} F1={m['f1']:.2f}")
            cells.append(cell)
        panel = np.hstack([img_cell, gt_cell] + cells)
        _imwrite(os.path.join(out_dir, f"{pair.sample_id}_tophat.png"),
                 panel)

    # CSV kayit
    if csv_rows:
        with open(os.path.join(out_dir, "param_study.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


# ------------------------------------------------------------------
# basari/basarisizlik bucketleme (karma dataset icin)
# ------------------------------------------------------------------

def split_success_failure(rows: List[Dict], pairs_by_id: Dict,
                          results_root: str, threshold: float) -> Dict:
    succ = _ensure(os.path.join(results_root, "successes"))
    fail = _ensure(os.path.join(results_root, "failures"))
    s_n = f_n = 0
    s_list, f_list = [], []
    for r in rows:
        if r.get("error"):
            continue
        key = (r["split"], r["sample_id"])
        pair = pairs_by_id.get(key)
        if pair is None:
            continue
        # 04_comparison'dan kopyala (panel zaten butun bilgiyi tasiyor)
        src = os.path.join(results_root, pair.split, "04_comparison",
                           f"{pair.sample_id}.png")
        if not os.path.exists(src):
            continue
        if r["f1"] >= threshold:
            dst = os.path.join(succ, f"{pair.split}__{pair.sample_id}.png")
            s_list.append({"split": pair.split,
                           "sample_id": pair.sample_id,
                           "image": pair.image_path,
                           "mask":  pair.mask_path,
                           "f1":    r["f1"], "iou": r["iou"],
                           "dice":  r["dice"]})
            s_n += 1
        else:
            dst = os.path.join(fail, f"{pair.split}__{pair.sample_id}.png")
            f_list.append({"split": pair.split,
                           "sample_id": pair.sample_id,
                           "image": pair.image_path,
                           "mask":  pair.mask_path,
                           "f1":    r["f1"], "iou": r["iou"],
                           "dice":  r["dice"]})
            f_n += 1
        # Buyuk dataset'lerde butun panelleri kopyalamak yerine link gibi
        # kullanmak icin: shutil.copy yerine sadece manifest yaziyoruz.
        # (panel zaten 04_comparison altinda ulasilabilir.)
    # Manifest dosyalari — karma dataset adaylar listesi
    with open(os.path.join(succ, "manifest.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "sample_id", "image",
                                          "mask", "f1", "iou", "dice"])
        w.writeheader()
        w.writerows(s_list)
    with open(os.path.join(fail, "manifest.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "sample_id", "image",
                                          "mask", "f1", "iou", "dice"])
        w.writeheader()
        w.writerows(f_list)
    return {"successes": s_n, "failures": f_n,
            "threshold": threshold}


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def build_karsilastirma(dataset_root: str, results_root: str,
                        rows: List[Dict], variant: str = "pipeline1") -> None:
    """datasets/karsilastirma[_<variant>]/ icine TUM panelleri F1-sirali kopyala.

    Isim formati: '<rank>_F1=<deger>_<split>_<sample>.png' � alfabetik
    sirayla en iyiden en k�t�ye akar.
    """
    import shutil
    folder_name = {"pipeline1": "karsilastirma",
                   "pipeline2": "karsilastirma2",
                   "pipeline3": "karsilastirma3",
                   "pipeline4": "karsilastirma4",
                   "pipeline5": "karsilastirma5",
                   "pipeline6": "karsilastirma6",
                   "pipeline7": "karsilastirma7",
                   "pipeline8": "karsilastirma8",
                   "pipeline9": "karsilastirma9",
                   "pipeline10": "karsilastirma10"}.get(variant,
                                                     f"karsilastirma_{variant}")
    dst = _ensure(os.path.join(dataset_root, "datasets", folder_name))
    # Once temizle
    for f in os.listdir(dst):
        full = os.path.join(dst, f)
        if os.path.isfile(full):
            os.remove(full)

    valid = [r for r in rows if not r.get("error") and r.get("f1") is not None]
    valid.sort(key=lambda r: float(r["f1"]), reverse=True)

    copied = 0
    for rank, r in enumerate(valid, start=1):
        src = os.path.join(results_root, r["split"], "04_comparison",
                           f"{r['sample_id']}.png")
        if not os.path.exists(src):
            continue
        f1 = f"{float(r['f1']):.3f}"
        name = f"{rank:04d}_F1={f1}_{r['split']}_{r['sample_id']}.png"
        shutil.copy2(src, os.path.join(dst, name))
        copied += 1
    print(f"  karsilastirma: {copied} panel -> {dst}")


def run(dataset_name: str, project_root: str, limit: int = 0,
        variant: str = "pipeline1") -> None:
    dataset_root = os.path.join(project_root, dataset_name)
    if not os.path.isdir(dataset_root):
        sys.exit(f"Dataset klasoru yok: {dataset_root}")

    cfg = _load_config(dataset_root)
    params = _params_from_cfg(cfg)
    # variant'a göre cikti klasoru: results/ (varsayilan) veya results_<variant>/
    results_dirname = "results" if variant == "pipeline1" else f"results_{variant}"
    results_root = _ensure(os.path.join(dataset_root, results_dirname))

    print(f"\n=== {dataset_name}  [variant={variant}] ===")
    pairs = load_pairs(dataset_name, dataset_root)
    if limit:
        pairs = pairs[:limit]
    print(f"  cifti sayisi: {len(pairs)}")

    save_every = int(cfg.get("save_stages_every", 25))
    rows: List[Dict] = []
    pairs_by_id = {(p.split, p.sample_id): p for p in pairs}

    t0 = time.time()
    for k, pair in enumerate(tqdm(pairs, desc=dataset_name, unit="img")):
        save_stages = (save_every > 0) and (k % save_every == 0)
        try:
            r = process_one(pair, params, results_root, save_stages,
                            variant=variant)
        except Exception as e:
            r = {"sample_id": pair.sample_id, "split": pair.split,
                 "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
    dt = time.time() - t0
    print(f"  islendi: {len(rows)} cift, sure: {dt:.1f}s "
          f"({dt/max(1,len(rows))*1000:.1f} ms/cift)")

    # CSV
    csv_path = os.path.join(results_root, "metrics_per_image.csv")
    fieldnames = ["sample_id", "split", "iou", "dice", "precision",
                  "recall", "f1", "accuracy", "fpr",
                  "gt_pixels", "pred_pixels",
                  "tp", "fp", "fn", "tn",
                  "image", "mask", "error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"  yazildi: {csv_path}")

    # Ozet
    valid = [r for r in rows if not r.get("error")]
    summary = summarize(valid)
    summary["dataset"] = dataset_name
    summary["params"] = asdict(params)
    txt_path = os.path.join(results_root, "metrics_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Toplam cift (basariyla islenen): {summary.get('n', 0)}\n")
        f.write(f"Pipeline parametreleri:\n")
        for k, v in summary["params"].items():
            f.write(f"  {k:24s} = {v}\n")
        f.write("\nMetrikler (mean / median / p05 / p95):\n")
        for key in ("iou", "dice", "precision", "recall", "f1",
                    "accuracy", "fpr"):
            f.write(f"  {key:9s}  "
                    f"mean={summary.get(f'{key}_mean', 0):.4f}  "
                    f"med={summary.get(f'{key}_median', 0):.4f}  "
                    f"p05={summary.get(f'{key}_p05', 0):.4f}  "
                    f"p95={summary.get(f'{key}_p95', 0):.4f}\n")
        # Split bazli ortalama F1
        per_split = {}
        for r in valid:
            per_split.setdefault(r["split"], []).append(r["f1"])
        f.write("\nSplit basina F1 ortalamasi:\n")
        for s, vals in sorted(per_split.items()):
            f.write(f"  {s:8s} n={len(vals):5d}  mean F1 = "
                    f"{float(np.mean(vals)):.4f}\n")
    print(f"  yazildi: {txt_path}")

    # Parametre calismasi
    pstudy_dir = os.path.join(results_root, "param_study")
    parameter_study(pairs, params, pstudy_dir,
                    int(cfg.get("param_study_samples", 5)))
    print(f"  parametre calismasi: {pstudy_dir}")

    # Basari/basarisizlik bucket'lari
    th = float(cfg.get("success_f1_threshold", 0.40))
    counts = split_success_failure(rows, pairs_by_id, results_root, th)
    print(f"  basari (F1>={th}): {counts['successes']}, "
          f"basarisiz: {counts['failures']}")

    # datasets/karsilastirma[_<variant>]/ icine F1-sirali panel galerisi
    build_karsilastirma(dataset_root, results_root, rows, variant=variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(LOADERS),
                    help="Hangi dataset'i isleyelim?")
    ap.add_argument("--limit", type=int, default=0,
                    help="(Hata ayiklama) ilk N cift ile sinirla. 0 = hepsi.")
    ap.add_argument("--variant", default="pipeline1",
                    choices=["pipeline1", "pipeline2", "pipeline3",
                             "pipeline4", "pipeline5", "pipeline6",
                             "pipeline7", "pipeline8", "pipeline9",
                             "pipeline10"],
                    help="pipeline1 = tek-olcek tophat (klasik), "
                         "pipeline2 = multi-olcek tophat + Frangi vesselness, "
                         "pipeline3 = yonlu cizgi-SE multi-olcek tophat, "
                         "pipeline4 = pipeline2 + son asama dilation, "
                         "pipeline5 = bilateral + histeresis-bagli fusion + "
                         "width-aware dilation (recall odakli).")
    args = ap.parse_args()
    project_root = os.path.dirname(os.path.abspath(__file__))
    run(args.dataset, project_root, limit=args.limit, variant=args.variant)


if __name__ == "__main__":
    main()
