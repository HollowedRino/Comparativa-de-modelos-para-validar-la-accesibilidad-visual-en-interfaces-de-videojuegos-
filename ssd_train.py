"""
ssd_train.py - SSD (torchvision) para detectar elementos de UI/HUD en capturas de videojuegos.

Es la "librería" del cuaderno modelo_ssd.ipynb (cumple el papel que Ultralytics cumple en
el cuaderno de YOLO). También se puede usar desde la consola.

Pensado para compararse con YOLO11 en igualdad de condiciones:
  * Lee EL MISMO data.yaml que YOLO (images/ + labels/), o un export COCO por partición.
  * Parte de pesos de COCO (torchvision) y solo reemplaza la cabeza de clasificación.
  * Copia la mecánica de entrenamiento de Ultralytics: optimizador (incluida la regla
    "auto"), lote nominal de 64 con acumulación de gradientes, weight decay escalado,
    calentamiento de lr y momentum, bajada lineal o coseno, EMA de los pesos, parada
    temprana, AMP y semilla determinista.
  * Copia el aumento de datos de Ultralytics: mosaico de 4 imágenes (y close_mosaic),
    transformación afín (traslación, escala, rotación, cizalla, perspectiva), HSV y
    volteos, con las mismas fórmulas y el mismo filtro de cajas. Letterbox con gris 114.
  * Valida con la EMA cada val_interval épocas (2 por defecto, siempre la última; sin pérdida
    de validación, que en torchvision exigiría una segunda pasada), guarda results.csv con los nombres de columna de
    Ultralytics y elige best.pt con el mismo fitness (0.1 * mAP@0.5 + 0.9 * mAP@0.5:0.95).
  * Métricas con pycocotools (mAP@0.5, mAP@0.5:0.95, AP por clase), P/R/F1 en el umbral
    de mayor F1 medio y matriz de confusión con los mismos criterios de Ultralytics.

Arquitecturas: "ssdlite_s8" (por defecto) es SSDLite con MobileNetV3 de COCO más un nivel de paso
8, anclas de 1x y 2x el paso de cada nivel con proporciones 1:1 a 8:1 y asignación con IoU 0.4.
"ssdlite" es el SSDLite de torchvision con escalas de ancla calculadas. "vgg16" es el SSD300.

Diferencias que no se pueden igualar (son parte del modelo): la función de pérdida,
las anclas de SSD y la arquitectura. Ultralytics valida con lotes rectangulares; aquí
el letterbox es cuadrado, pero la escala de los objetos es la misma.

Uso por consola:
  python ssd_train.py train --data data.yaml --yolo-args runs/<run_yolo>/args.yaml
  python ssd_train.py train --data data.yaml --set epochs=150 imgsz=1024 batch=8 optimizer=AdamW lr0=0.0005
  python ssd_train.py test  --weights runs_ssd/<run>/weights/best.pt --split test
  python ssd_train.py evalpreds --data data.yaml --split test --preds predictions.json
"""

import argparse
import contextlib
import csv
import io
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ----------------------------------------------------------------------------------
# Datos: se convierten ambos formatos (YOLO o COCO) a una lista de "records":
#   {"id": stem, "file": ruta, "width": W, "height": H,
#    "boxes": float32 (N,4) xyxy en píxeles, "labels": int64 (N,) en 1..C}
# La etiqueta 0 queda reservada para el fondo (convención de torchvision).
# ----------------------------------------------------------------------------------

def load_data_yaml(path):
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg.get("path")
    if root:
        root = Path(root)
        if not root.is_absolute():
            cand = (path.parent / root).resolve()
            root = cand if cand.exists() else root.resolve()
    else:
        root = path.parent
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return cfg, root, names


def img2label_path(img_path):
    # Misma regla que Ultralytics: .../images/xxx.png -> .../labels/xxx.txt
    s = str(img_path)
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    if sa in s:
        s = sb.join(s.rsplit(sa, 1))
    return str(Path(s).with_suffix(".txt"))


def list_images(entry, root):
    entries = entry if isinstance(entry, list) else [entry]
    files = []
    for e in entries:
        p = Path(e)
        p = p if p.is_absolute() else (root / p)
        if p.is_dir():
            files += [q for q in sorted(p.rglob("*")) if q.suffix.lower() in IMG_EXTS]
        elif p.suffix == ".txt":
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        q = Path(line)
                        files.append(q if q.is_absolute() else (p.parent / q).resolve())
        else:
            raise FileNotFoundError(f"No encuentro la partición: {p}")
    return files


def read_yolo_labels(lbl_path, W, H):
    boxes, labels = [], []
    if not os.path.exists(lbl_path):
        return boxes, labels
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if len(v) < 5:
                continue
            c = int(float(v[0]))
            nums = list(map(float, v[1:]))
            if len(nums) == 4:  # cx cy w h normalizados
                cx, cy, w, h = nums
                x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            else:  # polígono (formato seg): se usa su caja envolvente
                xs, ys = nums[0::2], nums[1::2]
                x1, y1, x2, y2 = min(xs) * W, min(ys) * H, max(xs) * W, max(ys) * H
            boxes.append([x1, y1, x2, y2])
            labels.append(c + 1)
    return boxes, labels


def resolve_coco_image(json_dir, file_name):
    fn = file_name.replace("\\", "/")
    base = os.path.basename(fn)
    for cand in (json_dir / fn.lstrip("/"), json_dir / "images" / base, json_dir / base):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"No encuentro la imagen '{file_name}' junto a {json_dir}")


def build_records(data_yaml, split):
    cfg, root, names = load_data_yaml(data_yaml)
    if split not in cfg or cfg[split] in (None, ""):
        raise KeyError(f"La partición '{split}' no está en {data_yaml}")
    entry = cfg[split]
    raw = []  # (ruta, boxes, labels)

    if isinstance(entry, str) and entry.endswith(".json"):
        jp = Path(entry)
        jp = jp if jp.is_absolute() else root / jp
        with open(jp, "r", encoding="utf-8") as f:
            coco = json.load(f)
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        if names is None:
            names = [c["name"] for c in cats]
        name2idx = {n: i + 1 for i, n in enumerate(names)}
        cat2label = {}
        for c in cats:
            if c["name"] not in name2idx:
                raise ValueError(f"Clase '{c['name']}' del JSON no está en 'names' del yaml")
            cat2label[c["id"]] = name2idx[c["name"]]
        by_img = {im["id"]: ([], []) for im in coco["images"]}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            by_img[a["image_id"]][0].append([x, y, x + w, y + h])
            by_img[a["image_id"]][1].append(cat2label[a["category_id"]])
        for im in coco["images"]:
            b, l = by_img[im["id"]]
            raw.append((resolve_coco_image(jp.parent, im["file_name"]), b, l))
    else:
        if names is None:
            raise ValueError("Falta 'names' en el data.yaml")
        for p in list_images(entry, root):
            with Image.open(p) as im:
                W, H = im.size
            b, l = read_yolo_labels(img2label_path(p), W, H)
            raw.append((p, b, l))

    records, seen = [], {}
    for p, b, l in raw:
        with Image.open(p) as im:
            W, H = im.size
        b = np.array(b, dtype=np.float32).reshape(-1, 4)
        l = np.array(l, dtype=np.int64)
        if len(b):
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
            keep = ((b[:, 2] - b[:, 0]) >= 1) & ((b[:, 3] - b[:, 1]) >= 1)
            b, l = b[keep], l[keep]
        # image_id = nombre del archivo sin extensión (igual que el JSON de Ultralytics)
        stem = Path(p).stem
        if stem in seen:
            seen[stem] += 1
            print(f"[aviso] nombre repetido '{stem}' en {split}; se renombra el id", file=sys.stderr)
            stem = f"{stem}_{seen[stem]}"
        else:
            seen[stem] = 0
        records.append({"id": stem, "file": str(p), "width": W, "height": H, "boxes": b, "labels": l})
    return records, names


# ----------------------------------------------------------------------------------
# Métricas (no dependen de torch: sirven igual para SSD y para predicciones de YOLO)
# preds: {image_id: {"boxes": (n,4) xyxy, "scores": (n,), "labels": (n,) en 1..C}}
# ----------------------------------------------------------------------------------

def preds_to_coco(preds):
    out = []
    for iid, p in preds.items():
        for (x1, y1, x2, y2), s, c in zip(p["boxes"].tolist(), p["scores"].tolist(), p["labels"].tolist()):
            out.append({"image_id": iid, "category_id": int(c),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(float(s), 5)})
    return out


def coco_to_preds(dets):
    tmp = {}
    for d in dets:
        iid = str(d["image_id"])
        x, y, w, h = d["bbox"]
        t = tmp.setdefault(iid, ([], [], []))
        t[0].append([x, y, x + w, y + h]); t[1].append(d["score"]); t[2].append(d["category_id"])
    return {k: {"boxes": np.array(v[0], np.float32).reshape(-1, 4),
                "scores": np.array(v[1], np.float32),
                "labels": np.array(v[2], np.int64)} for k, v in tmp.items()}


def coco_metrics(records, preds, names, max_dets=300):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, aid = [], [], 1
    for r in records:
        images.append({"id": r["id"], "width": r["width"], "height": r["height"]})
        for (x1, y1, x2, y2), c in zip(r["boxes"].tolist(), r["labels"].tolist()):
            anns.append({"id": aid, "image_id": r["id"], "category_id": int(c),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            aid += 1
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    ids = {r["id"] for r in records}
    dets = [d for d in preds_to_coco(preds) if d["image_id"] in ids]

    res = {"mAP50": 0.0, "mAP50_95": 0.0, "per_class": []}
    ngt = np.bincount(np.concatenate([r["labels"] for r in records] + [np.zeros(0, np.int64)]),
                      minlength=len(names) + 1)
    if not dets or not anns:
        res["per_class"] = [{"class": n, "instances": int(ngt[i + 1]), "AP50": float("nan"),
                             "AP50_95": float("nan")} for i, n in enumerate(names)]
        return res

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"info": {}, "licenses": [], "images": images, "annotations": anns, "categories": cats}
        gt.createIndex()
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.params.maxDets = [1, 10, max_dets]  # COCO limita a 100 por defecto; un HUD puede tener más
        E.evaluate(); E.accumulate()
    prec = E.eval["precision"]  # [IoU, recall, clase, área, maxDets]
    # Se calcula directo de la tabla de precisión con el límite de 300 cajas. No se usa E.stats[0]
    # porque summarize() lo calcula siempre con 100 cajas y, al cambiar maxDets, devuelve -1.
    p_all, p_50 = prec[:, :, :, 0, -1], prec[0, :, :, 0, -1]
    res["mAP50_95"] = float(p_all[p_all > -1].mean()) if (p_all > -1).any() else 0.0
    res["mAP50"] = float(p_50[p_50 > -1].mean()) if (p_50 > -1).any() else 0.0
    res["pr50"], res["rec_thrs"] = prec[0, :, :, 0, -1], E.params.recThrs  # curva PR con IoU 0.5
    for k, n in enumerate(names):
        p_all = prec[:, :, k, 0, -1]
        p_50 = prec[0, :, k, 0, -1]
        ap = float(p_all[p_all > -1].mean()) if (p_all > -1).any() and ngt[k + 1] else float("nan")
        ap50 = float(p_50[p_50 > -1].mean()) if (p_50 > -1).any() and ngt[k + 1] else float("nan")
        res["per_class"].append({"class": n, "instances": int(ngt[k + 1]), "AP50": ap50, "AP50_95": ap})
    return res


def _iou_np(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).prod(-1)
    ab = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match_by_class(records, preds, nc, iou_thr=0.5):
    """Emparejamiento voraz por puntaje. Devuelve, por clase, puntajes y si cada
    detección es VP, más el nº de cajas reales. Filtrar por umbral después no cambia
    los emparejamientos de las detecciones con mayor puntaje."""
    scores = [[] for _ in range(nc + 1)]
    tps = [[] for _ in range(nc + 1)]
    ngt = np.zeros(nc + 1, np.int64)
    for r in records:
        p = preds.get(r["id"])
        for c in range(1, nc + 1):
            g = r["boxes"][r["labels"] == c]
            ngt[c] += len(g)
            if p is None:
                continue
            m = p["labels"] == c
            if not m.any():
                continue
            b, s = p["boxes"][m], p["scores"][m]
            order = np.argsort(-s)
            b, s = b[order], s[order]
            ious = _iou_np(b, g)
            used = np.zeros(len(g), bool)
            for i in range(len(b)):
                tp = False
                if len(g):
                    cand = np.where(used, -1.0, ious[i])
                    j = int(cand.argmax())
                    if cand[j] >= iou_thr:
                        used[j] = True
                        tp = True
                scores[c].append(float(s[i]))
                tps[c].append(tp)
    return [np.array(x, np.float32) for x in scores], [np.array(x, bool) for x in tps], ngt


def prf(scores, tps, ngt, thr):
    m = scores >= thr
    tp = int(tps[m].sum()); fp = int(m.sum() - tp); fn = int(ngt - tp)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F1": f1}


def best_conf_per_class(records, preds, nc, default=0.25):
    """Umbral de confianza por clase que maximiza F1 (se elige en VALIDACIÓN)."""
    S, T, N = match_by_class(records, preds, nc)
    thrs = [default] * (nc + 1)
    for c in range(1, nc + 1):
        if N[c] == 0 or len(S[c]) == 0:
            continue
        grid = np.arange(0.05, 0.96, 0.01)
        f1s = [prf(S[c], T[c], N[c], t)["F1"] for t in grid]
        thrs[c] = float(grid[int(np.argmax(f1s))])
    return thrs


def prf_report(records, preds, names, thrs):
    nc = len(names)
    S, T, N = match_by_class(records, preds, nc)
    rows = []
    for c in range(1, nc + 1):
        row = {"class": names[c - 1], "conf": thrs[c]}
        row.update(prf(S[c], T[c], N[c], thrs[c]))
        rows.append(row)
    return rows


def write_report(out_dir, tag, cm, rows, extra=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_cls = {r["class"]: r for r in rows}
    with open(out_dir / f"per_class_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "instances", "AP50", "AP50_95", "conf", "TP", "FP", "FN", "P", "R", "F1"])
        for pc in cm["per_class"]:
            r = by_cls[pc["class"]]
            w.writerow([pc["class"], pc["instances"], f"{pc['AP50']:.4f}", f"{pc['AP50_95']:.4f}",
                        f"{r['conf']:.2f}", r["TP"], r["FP"], r["FN"], f"{r['P']:.4f}", f"{r['R']:.4f}", f"{r['F1']:.4f}"])
    summary = {"split": tag, "mAP50": cm["mAP50"], "mAP50_95": cm["mAP50_95"]}
    if extra:
        summary.update(extra)
    summary["per_class"] = [{**pc, **by_cls[pc["class"]]} for pc in cm["per_class"]]
    with open(out_dir / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n== {tag} ==  mAP@0.5 = {cm['mAP50']:.4f}   mAP@0.5:0.95 = {cm['mAP50_95']:.4f}")
    print(f"{'clase':<16}{'n':>6}{'AP50':>8}{'AP50-95':>9}{'conf':>6}{'P':>7}{'R':>7}{'F1':>7}")
    for pc in cm["per_class"]:
        r = by_cls[pc["class"]]
        print(f"{pc['class'][:15]:<16}{pc['instances']:>6}{pc['AP50']:>8.3f}{pc['AP50_95']:>9.3f}"
              f"{r['conf']:>6.2f}{r['P']:>7.3f}{r['R']:>7.3f}{r['F1']:>7.3f}")
    if extra:
        for k, v in extra.items():
            print(f"{k}: {v}")
    return summary




def pr_f1_curves(records, preds, nc, iou_thr=0.5, n=1000):
    """Curvas de precisión, recall y F1 contra la confianza, por clase, con IoU 0.5.
    Igual que Ultralytics: el punto de operación es la confianza con mayor F1 medio
    entre las clases que tienen cajas reales."""
    S, T, N = match_by_class(records, preds, nc, iou_thr)
    px = np.linspace(0, 1, n)
    P, R = np.zeros((nc, n)), np.zeros((nc, n))
    for c in range(1, nc + 1):
        s, t = S[c], T[c]
        if len(s) == 0 or N[c] == 0:
            continue
        order = np.argsort(-s)
        s, t = s[order], t[order]
        tpc, fpc = np.cumsum(t), np.cumsum(~t)
        k = np.searchsorted(-s, -px, side="right")  # detecciones con confianza >= px
        idx = np.maximum(k - 1, 0)
        tp = np.where(k > 0, tpc[idx], 0)
        fp = np.where(k > 0, fpc[idx], 0)
        R[c - 1] = tp / N[c]
        P[c - 1] = np.where(k > 0, tp / np.maximum(tp + fp, 1), 1.0)
    F1 = 2 * P * R / (P + R + 1e-16)
    valid = N[1:] > 0
    i = int(F1[valid].mean(0).argmax()) if valid.any() else 0
    return {"px": px, "p": P, "r": R, "f1": F1, "valid": valid, "i": i, "ngt": N[1:]}


def confusion_matrix(records, preds, nc, conf=0.25, iou_thr=0.45):
    """Matriz de confusión como la de Ultralytics: filas = predicción, columnas = clase real,
    la última fila y columna son el fondo. Empareja sin mirar la clase, con IoU > 0.45 y
    confianza >= 0.25."""
    M = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    for r in records:
        gt_b, gt_c = r["boxes"], r["labels"] - 1
        p = preds.get(r["id"])
        if p is not None:
            m = p["scores"] >= conf
            dt_b, dt_c = p["boxes"][m], p["labels"][m] - 1
        else:
            dt_b, dt_c = np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
        if len(gt_c) == 0:
            for c in dt_c:
                M[c, nc] += 1
            continue
        if len(dt_c) == 0:
            for c in gt_c:
                M[nc, c] += 1
            continue
        iou = _iou_np(gt_b, dt_b)
        x = np.where(iou > iou_thr)
        if len(x[0]):
            matches = np.stack([x[0], x[1], iou[x[0], x[1]]], 1)
            if len(x[0]) > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        else:
            matches = np.zeros((0, 3))
        m0, m1 = matches[:, 0].astype(int), matches[:, 1].astype(int)
        for i, gc in enumerate(gt_c):
            j = m0 == i
            if j.sum() == 1:
                M[dt_c[m1[j][0]], gc] += 1
            else:
                M[nc, gc] += 1
        for i, dc in enumerate(dt_c):
            if not (m1 == i).any():
                M[dc, nc] += 1
    return M


def summarize(records, preds, names, max_dets=300):
    """Todas las métricas de un conjunto de predicciones (sirve igual para SSD y YOLO)."""
    nc = len(names)
    cm = coco_metrics(records, preds, names, max_dets)
    cv = pr_f1_curves(records, preds, nc)
    i, valid = cv["i"], cv["valid"]
    per_class = []
    for k, pc in enumerate(cm["per_class"]):
        if not valid[k]:
            continue
        p, r = float(cv["p"][k, i]), float(cv["r"][k, i])
        per_class.append({"clase": names[k], "instancias": int(cv["ngt"][k]), "precision": p, "recall": r,
                          "F1": 2 * p * r / (p + r + 1e-9), "AP50": pc["AP50"], "AP50_95": pc["AP50_95"]})
    return SimpleNamespace(
        names=names, preds=preds, curves=cv, conf_opt=float(cv["px"][i]),
        mp=float(cv["p"][valid, i].mean()) if valid.any() else 0.0,
        mr=float(cv["r"][valid, i].mean()) if valid.any() else 0.0,
        map50=cm["mAP50"], map=cm["mAP50_95"], per_class=per_class, coco=cm,
        matrix=confusion_matrix(records, preds, nc))


# ----------------------------------------------------------------------------------
# Hiperparámetros
# ----------------------------------------------------------------------------------

DEFAULTS = {  # = valores por defecto de Ultralytics para lo que SSD puede usar
    "epochs": 100, "patience": 100, "imgsz": 640, "batch": 16, "nbs": 64,
    "optimizer": "auto", "lr0": 0.01, "lrf": 0.01, "cos_lr": False, "momentum": 0.937,
    "weight_decay": 0.0005, "warmup_epochs": 3.0, "warmup_momentum": 0.8, "warmup_bias_lr": 0.1,
    "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "degrees": 0.0, "translate": 0.1, "scale": 0.5,
    "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.5, "mosaic": 1.0, "close_mosaic": 10,
    "mixup": 0.0, "copy_paste": 0.0, "seed": 0, "deterministic": True, "amp": True, "workers": 8,
    "device": None, "iou": 0.7, "max_det": 300,
    "val_interval": 2,   # solo SSD: valida cada 2 epocas (y siempre en la ultima) para que cada epoca tarde menos
}


def resolve_hparams(overrides=None, yolo_args=None, verbose=True):
    """Prioridad: overrides > args.yaml de YOLO > valores por defecto de Ultralytics.
    Devuelve (hp, ignorados). Los ignorados son claves propias de YOLO, como box, cls,
    dfl, dropout o freeze, que no tienen equivalente en SSD."""
    hp = dict(DEFAULTS)
    src = {}
    if yolo_args:
        with open(yolo_args, "r", encoding="utf-8") as f:
            src.update(yaml.safe_load(f) or {})
    src.update(overrides or {})
    ignored = {}
    for k, v in src.items():
        if k in hp:
            if v is not None or k == "device":
                hp[k] = v
        else:
            ignored[k] = v
    if isinstance(hp["imgsz"], (list, tuple)):
        hp["imgsz"] = int(max(hp["imgsz"]))
    if not isinstance(hp["batch"], int) or hp["batch"] < 1:
        raise ValueError(f"batch={hp['batch']}: usa un lote fijo (batch=-1 o fracción no se puede copiar)")
    for k in ("mixup", "copy_paste"):
        if hp[k]:
            print(f"[aviso] {k}={hp[k]} no está implementado en el SSD; se usa 0", file=sys.stderr)
            hp[k] = 0.0
    return hp, ignored


# ----------------------------------------------------------------------------------
# Aumento de datos con las mismas fórmulas de Ultralytics (numpy + OpenCV, imágenes BGR)
# ----------------------------------------------------------------------------------

def imread(path):
    """Lee con OpenCV aunque la ruta tenga tildes o eñes (Windows)."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))


def load_resized(path, imgsz, augment):
    """Como load_image de Ultralytics: lleva el lado mayor a imgsz sin deformar."""
    img = imread(path)
    h0, w0 = img.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        w, h = min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)
        interp = cv2.INTER_LINEAR if (augment or r > 1) else cv2.INTER_AREA
        img = cv2.resize(img, (w, h), interpolation=interp)
    return img, (img.shape[1] / w0, img.shape[0] / h0)


def letterbox_np(img, size, color=(114, 114, 114)):
    """Como LetterBox de Ultralytics: escala sin deformar y rellena centrado con gris."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, left, top


def augment_hsv(img, hgain=0.5, sgain=0.5, vgain=0.5):
    """Como RandomHSV de Ultralytics: tono desplazado, saturación y brillo multiplicados."""
    if not (hgain or sgain or vgain):
        return img
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain]
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x + r[0] * 180) % 180).astype(np.uint8)
    lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(np.uint8)
    lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(np.uint8)
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR)


def box_candidates(b1, b2, wh_thr=2, ar_thr=100, area_thr=0.1, eps=1e-16):
    """Filtro de Ultralytics: descarta cajas de 2 px o menos, las que perdieron más del 90 %
    de su área y las de proporción mayor a 100:1."""
    w1, h1 = b1[:, 2] - b1[:, 0], b1[:, 3] - b1[:, 1]
    w2, h2 = b2[:, 2] - b2[:, 0], b2[:, 3] - b2[:, 1]
    ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)


def random_perspective(img, boxes, labels, border=0, degrees=0.0, translate=0.1, scale=0.5,
                       shear=0.0, perspective=0.0):
    """Como RandomPerspective de Ultralytics. border = -imgsz/2 tras un mosaico."""
    height, width = img.shape[0] + border * 2, img.shape[1] + border * 2
    C = np.eye(3, dtype=np.float32)
    C[0, 2], C[1, 2] = -img.shape[1] / 2, -img.shape[0] / 2
    P = np.eye(3, dtype=np.float32)
    P[2, 0], P[2, 1] = random.uniform(-perspective, perspective), random.uniform(-perspective, perspective)
    R = np.eye(3, dtype=np.float32)
    a, s = random.uniform(-degrees, degrees), random.uniform(1 - scale, 1 + scale)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)
    S = np.eye(3, dtype=np.float32)
    S[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    S[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    T = np.eye(3, dtype=np.float32)
    T[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * width
    T[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * height
    M = T @ S @ R @ P @ C
    if border != 0 or (M != np.eye(3)).any():
        if perspective:
            img = cv2.warpPerspective(img, M, dsize=(width, height), borderValue=(114, 114, 114))
        else:
            img = cv2.warpAffine(img, M[:2], dsize=(width, height), borderValue=(114, 114, 114))
    n = len(boxes)
    if n:
        xy = np.ones((n * 4, 3), dtype=np.float32)
        xy[:, :2] = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
        xy = xy @ M.T
        xy = (xy[:, :2] / xy[:, 2:3] if perspective else xy[:, :2]).reshape(n, 8)
        x, y = xy[:, [0, 2, 4, 6]], xy[:, [1, 3, 5, 7]]
        new = np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], 1)
        new[:, [0, 2]] = new[:, [0, 2]].clip(0, width)
        new[:, [1, 3]] = new[:, [1, 3]].clip(0, height)
        keep = box_candidates(boxes * s, new)
        boxes, labels = new[keep], labels[keep]
    return img, boxes.astype(np.float32).reshape(-1, 4), labels


class TrainDataset:
    """Entrenamiento con el mismo flujo de Ultralytics:
    mosaico (prob. mosaic) o letterbox -> RandomPerspective -> HSV -> volteos."""

    def __init__(self, records, imgsz, hp):
        self.records, self.s = records, imgsz
        self.hp = {k: hp[k] for k in ("mosaic", "degrees", "translate", "scale", "shear", "perspective",
                                      "hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr")}
        self.mosaic = float(hp["mosaic"])

    def __len__(self):
        return len(self.records)

    def _load(self, i):
        r = self.records[i]
        img, (rx, ry) = load_resized(r["file"], self.s, augment=True)
        b = r["boxes"].copy()
        b[:, [0, 2]] *= rx
        b[:, [1, 3]] *= ry
        return img, b, r["labels"].copy()

    def _mosaic4(self, i):
        s = self.s
        yc, xc = (int(random.uniform(s // 2, 2 * s - s // 2)) for _ in range(2))
        idxs = [i] + random.choices(range(len(self.records)), k=3)
        img4 = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        all_b, all_l = [], []
        for k, idx in enumerate(idxs):
            img, b, l = self._load(idx)
            h, w = img.shape[:2]
            if k == 0:    # arriba a la izquierda
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif k == 1:  # arriba a la derecha
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif k == 2:  # abajo a la izquierda
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:         # abajo a la derecha
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
            img4[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            padw, padh = x1a - x1b, y1a - y1b
            all_b.append(b + np.array([padw, padh, padw, padh], np.float32))
            all_l.append(l)
        b = np.concatenate(all_b).reshape(-1, 4).clip(0, 2 * s)
        l = np.concatenate(all_l)
        keep = ((b[:, 2] - b[:, 0]) > 0) & ((b[:, 3] - b[:, 1]) > 0)
        return img4, b[keep], l[keep]

    def get(self, i):
        """Devuelve la imagen aumentada (BGR uint8), cajas xyxy y etiquetas. La usa también
        la vista previa del cuaderno, así que lo que se ve es lo que entrena."""
        hp = self.hp
        if self.mosaic and random.random() < self.mosaic:
            img, b, l = self._mosaic4(i)
            border = -self.s // 2
        else:
            img, b, l = self._load(i)
            img, r, left, top = letterbox_np(img, self.s)
            b = b * r + np.array([left, top, left, top], np.float32)
            border = 0
        img, b, l = random_perspective(img, b, l, border, hp["degrees"], hp["translate"], hp["scale"],
                                       hp["shear"], hp["perspective"])
        img = augment_hsv(img, hp["hsv_h"], hp["hsv_s"], hp["hsv_v"])
        if hp["flipud"] and random.random() < hp["flipud"]:
            img = np.flipud(img)
            b[:, [1, 3]] = img.shape[0] - b[:, [3, 1]]
        if hp["fliplr"] and random.random() < hp["fliplr"]:
            img = np.fliplr(img)
            b[:, [0, 2]] = img.shape[1] - b[:, [2, 0]]
        return np.ascontiguousarray(img), b.astype(np.float32), l

    def __getitem__(self, i):
        import torch
        img, b, l = self.get(i)
        t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1).float().div_(255)
        return t, {"boxes": torch.from_numpy(b).reshape(-1, 4), "labels": torch.from_numpy(l).long()}, i, None


class EvalDataset:
    """Validación, prueba e inferencia: lado mayor a imgsz y letterbox, sin aumentos."""

    def __init__(self, records, imgsz):
        self.records, self.s = records, imgsz

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch
        r = self.records[i]
        img, (rx, ry) = load_resized(r["file"], self.s, augment=False)
        img, _, left, top = letterbox_np(img, self.s)
        b = r["boxes"].copy()
        b[:, [0, 2]] = b[:, [0, 2]] * rx + left
        b[:, [1, 3]] = b[:, [1, 3]] * ry + top
        t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1).float().div_(255)
        return t, {"boxes": torch.from_numpy(b).reshape(-1, 4), "labels": torch.from_numpy(r["labels"]).long()}, \
            i, (rx, ry, left, top)


def record_from_path(path):
    """Registro sin cajas para predecir una imagen suelta."""
    with Image.open(path) as im:
        W, H = im.size
    return {"id": Path(path).stem, "file": str(path), "width": W, "height": H,
            "boxes": np.zeros((0, 4), np.float32), "labels": np.zeros(0, np.int64)}


def collate(batch):
    return tuple(zip(*batch))


def _palette(i):
    c = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
         (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
         (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132), (133, 0, 82), (255, 56, 203)]
    return c[int(i) % len(c)]


def plot_batch(imgs, targets, names, path, max_n=16):
    """Como train_batch0.jpg de Ultralytics: lote aumentado con sus cajas."""
    n = min(len(imgs), max_n)
    s = imgs[0].shape[-1]
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    tile = int(s * min(1.0, 1920 / (cols * s)))
    canvas = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
    for k in range(n):
        im = (imgs[k].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
        im = np.ascontiguousarray(cv2.resize(im, (tile, tile)))
        f = tile / s
        for b, l in zip(targets[k]["boxes"].tolist(), targets[k]["labels"].tolist()):
            p1, p2 = (int(b[0] * f), int(b[1] * f)), (int(b[2] * f), int(b[3] * f))
            cv2.rectangle(im, p1, p2, _palette(l - 1), 1)
            cv2.putText(im, names[l - 1], (p1[0], max(p1[1] - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                        _palette(l - 1), 1, cv2.LINE_AA)
        y, x = divmod(k, cols)
        canvas[y * tile:(y + 1) * tile, x * tile:(x + 1) * tile] = im
    imwrite(path, canvas)


# ----------------------------------------------------------------------------------
# Todo lo que usa torch
# ----------------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def select_device(d=None):
    torch = _torch()
    if d is None or d == "":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if isinstance(d, int) or (isinstance(d, str) and d.isdigit()):
        return torch.device(f"cuda:{int(d)}")
    return torch.device(d)


def init_seeds(seed=0, deterministic=False):
    """Como init_seeds de Ultralytics."""
    torch = _torch()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False   # desactivado a pedido, cuDNN no prueba algoritmos al inicio
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["PYTHONHASHSEED"] = str(seed)
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False


def _worker_init(worker_id):
    torch = _torch()
    s = torch.initial_seed() % 2 ** 32
    random.seed(s + worker_id); np.random.seed((s + worker_id) % 2 ** 32)


def anchor_scales_from_data(records, n=7, q_lo=2.0, q_hi=99.5):
    """Escalas de las anclas (fracción del lado de la entrada) a partir del tamaño de las
    cajas de entrenamiento tras el letterbox. Las de torchvision empiezan en 0.07-0.2, que
    a 1024 px son anclas de 70-200 px: demasiado grandes para el texto pequeño de un HUD."""
    s = []
    for r in records:
        if len(r["boxes"]):
            side = max(r["width"], r["height"])
            w = (r["boxes"][:, 2] - r["boxes"][:, 0]) / side
            h = (r["boxes"][:, 3] - r["boxes"][:, 1]) / side
            s.append(np.sqrt(w * h))
    s = np.concatenate(s) if s else np.array([0.05, 0.9])
    lo = float(np.clip(np.percentile(s, q_lo), 0.01, 0.5))
    hi = float(np.clip(np.percentile(s, q_hi), lo * 4, 1.0))
    return [round(float(x), 4) for x in np.geomspace(lo, hi, n)]


def _no_resize(image, target=None):
    """Reemplaza GeneralizedRCNNTransform.resize: la imagen ya viene con letterbox a imgsz."""
    return image, target


# Opcion B: nivel extra de paso 8 y anclas atadas al paso de cada nivel
S8_STRIDES = (8, 16, 32, 64, 128, 256)   # paso de cada nivel en pixeles de la entrada
S8_MULTS = (1.0, 2.0)                    # lado del ancla = paso por cada multiplo
S8_RATIOS = (1.0, 2.0, 4.0, 8.0)         # proporcion ancho:alto, la UI casi siempre es horizontal
S8_MATCH_IOU = 0.4                       # IoU minimo para que un ancla aprenda de una caja (SSD usa 0.5)


def anchor_wh(arch, imgsz, scales=None):
    """Formas de las anclas de cada nivel, como (ancho, alto) en fraccion del lado de la entrada.
    Para "ssdlite" reproduce la formula de torchvision con las escalas dadas."""
    if arch == "ssdlite_s8":
        return [[(st * m * math.sqrt(a) / imgsz, st * m / math.sqrt(a) / imgsz) for m in S8_MULTS for a in S8_RATIOS]
                for st in S8_STRIDES]
    aspect = [[2], [2, 3], [2, 3], [2, 3], [2], [2]] if arch == "vgg16" else [[2, 3] for _ in range(6)]
    out = []
    for k, ars in enumerate(aspect):
        s, s2 = scales[k], math.sqrt(scales[k] * scales[k + 1])
        wh = [(s, s), (s2, s2)]
        for a in ars:
            r = math.sqrt(a)
            wh += [(s * r, s / r), (s / r, s * r)]
        out.append([(min(w, 1.0), min(h, 1.0)) for w, h in wh])
    return out


def anchor_strides(arch):
    return list(S8_STRIDES) if arch == "ssdlite_s8" else ([8, 16, 32, 64, 100, 300] if arch == "vgg16"
                                                           else [16, 32, 64, 128, 256, 512])


def anchor_coverage(records, arch, imgsz, scales=None, iou_thr=None, max_boxes=3000, seed=0):
    """Mejor IoU que logra cada caja real de entrenamiento con alguna ancla del modelo, tras el
    letterbox. Si es menor que el umbral de asignacion, esa caja aprende de una sola ancla forzada."""
    iou_thr = iou_thr if iou_thr is not None else (S8_MATCH_IOU if arch == "ssdlite_s8" else 0.5)
    wh = anchor_wh(arch, imgsz, scales)
    A = []
    for st, pares in zip(anchor_strides(arch), wh):
        f = math.ceil(imgsz / st)
        c = (np.arange(f) + 0.5) / f * imgsz
        cx, cy = [v.ravel() for v in np.meshgrid(c, c)]
        for w, h in pares:
            w, h = w * imgsz, h * imgsz
            A.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
    A = np.concatenate(A).astype(np.float32)
    # Cajas tras el letterbox; si hay muchas se toma una muestra al azar para que tarde segundos
    B, L = [], []
    for r in records:
        if len(r["boxes"]):
            k = imgsz / max(r["width"], r["height"])
            off = np.array([(imgsz - r["width"] * k) / 2, (imgsz - r["height"] * k) / 2] * 2, np.float32)
            B.append(r["boxes"] * k + off)
            L.append(r["labels"])
    B, L = np.concatenate(B), np.concatenate(L)
    if max_boxes and len(B) > max_boxes:
        idx = np.random.default_rng(seed).choice(len(B), max_boxes, replace=False)
        B, L = B[idx], L[idx]
    best = np.concatenate([_iou_np(B[i:i + 16], A).max(1) for i in range(0, len(B), 16)])
    return {"iou_thr": iou_thr, "anchors": len(A), "labels": L, "best_iou": best}


class AnchorsUI:
    """Generador de anclas de la opcion B. Reutiliza la logica de DefaultBoxGenerator de
    torchvision con una lista libre de formas por nivel."""

    @staticmethod
    def build(wh_per_level):
        import torch
        from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
        gen = DefaultBoxGenerator([[2] for _ in wh_per_level], scales=[0.1] * (len(wh_per_level) + 1))
        gen._wh_pairs = [torch.tensor(w, dtype=torch.float32) for w in wh_per_level]
        gen.num_anchors_per_location = partial(_num_anchors, [len(w) for w in wh_per_level])
        return gen


def _num_anchors(n):
    return list(n)


def _backbone_s8(base):
    """Parte el backbone de SSDLite (MobileNetV3 con pesos de COCO) para sacar tambien la salida
    de paso 8, igual que torchvision saca la de paso 16 (capa de expansion del bloque que reduce).
    Quedan 6 niveles: pasos 8, 16, 32 y tres capas extra de 64, 128 y 256."""
    import torch.nn as nn
    from collections import OrderedDict
    f0, f1 = base.features
    c3 = max(i for i in range(len(f0) - 1) if getattr(f0[i], "_is_cn", False))

    class BackboneS8(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Sequential(*f0[:c3], f0[c3].block[0]),         # hasta la expansion del bloque de paso 16 -> paso 8
                nn.Sequential(f0[c3].block[1:], *f0[c3 + 1:]),    # resto hasta la expansion de paso 32 -> paso 16
                f1)                                                # resto del MobileNetV3 -> paso 32
            self.extra = nn.ModuleList(list(base.extra)[:3])       # pasos 64, 128 y 256

        def forward(self, x):
            out = []
            for b in self.features:
                x = b(x)
                out.append(x)
            for b in self.extra:
                x = b(x)
                out.append(x)
            return OrderedDict((str(i), v) for i, v in enumerate(out))

    return BackboneS8()


def build_model(arch, num_classes, imgsz, scales, pretrained=True, nms=0.7, max_det=300):
    import torch.nn as nn
    from torchvision.models.detection import (ssd300_vgg16, SSD300_VGG16_Weights,
                                              ssdlite320_mobilenet_v3_large,
                                              SSDLite320_MobileNet_V3_Large_Weights)
    from torchvision.models.detection import _utils as det_utils
    from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
    from torchvision.models.detection.ssd import SSDClassificationHead
    from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    if arch == "vgg16":
        kw = {"weights": SSD300_VGG16_Weights.COCO_V1} if pretrained else {"weights": None, "weights_backbone": None}
        model = ssd300_vgg16(**kw)
        aspect, native = [[2], [2, 3], [2, 3], [2, 3], [2], [2]], (300, 300)
    elif arch in ("ssdlite", "ssdlite_s8"):
        kw = ({"weights": SSDLite320_MobileNet_V3_Large_Weights.COCO_V1} if pretrained
              else {"weights": None, "weights_backbone": None})
        model = ssdlite320_mobilenet_v3_large(**kw)
        aspect, native = [[2, 3] for _ in range(6)], (320, 320)
    else:
        raise ValueError(arch)

    if arch == "ssdlite_s8":
        # Opcion B: backbone con salida de paso 8, anclas atadas al paso y asignacion con IoU 0.4.
        # Las dos cabezas empiezan de cero porque cambia el numero de anclas por posicion.
        from torchvision.models.detection.ssdlite import SSDLiteHead
        model.backbone = _backbone_s8(model.backbone)
        model.anchor_generator = AnchorsUI.build(anchor_wh(arch, imgsz))
        in_ch = det_utils.retrieve_out_channels(model.backbone, native)
        norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
        model.head = SSDLiteHead(in_ch, model.anchor_generator.num_anchors_per_location(), num_classes, norm)
        model.proposal_matcher = det_utils.SSDMatcher(S8_MATCH_IOU)
        t = model.transform
        model.transform = GeneralizedRCNNTransform(imgsz, imgsz, t.image_mean, t.image_std,
                                                   size_divisible=1, fixed_size=(imgsz, imgsz))
        model.transform.resize = _no_resize
        model.score_thresh = 0.001
        model.nms_thresh = nms
        model.detections_per_img = max_det
        model.topk_candidates = 400
        return model

    # 1) Anclas: mismas proporciones que el modelo de COCO (la cabeza de regresión
    #    preentrenada sigue sirviendo) pero con escalas ajustadas al tamaño de la UI.
    model.anchor_generator = DefaultBoxGenerator(aspect, scales=list(scales))
    num_anchors = model.anchor_generator.num_anchors_per_location()

    # 2) Nueva cabeza de clasificación para nuestras clases (+1 por el fondo).
    in_ch = det_utils.retrieve_out_channels(model.backbone, native)
    if arch == "vgg16":
        model.head.classification_head = SSDClassificationHead(in_ch, num_anchors, num_classes)
    else:
        norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
        model.head.classification_head = SSDLiteClassificationHead(in_ch, num_anchors, num_classes, norm)

    # 3) La imagen ya llega con letterbox a imgsz x imgsz; este paso solo normaliza.
    #    Se anula el redimensionado de torchvision: llevaba 1024 a 1024 sin cambiar nada y, con el
    #    modo determinista, usaba una version lenta de interpolate escrita en Python.
    t = model.transform
    model.transform = GeneralizedRCNNTransform(imgsz, imgsz, t.image_mean, t.image_std,
                                               size_divisible=1, fixed_size=(imgsz, imgsz))
    model.transform.resize = _no_resize

    # 4) Igual que la validación de Ultralytics: conf 0.001, NMS con IoU 0.7, hasta 300 cajas.
    model.score_thresh = 0.001
    model.nms_thresh = nms
    model.detections_per_img = max_det
    model.topk_candidates = 400
    return model


def build_optimizer(model, name, lr, momentum, decay, iterations, nc):
    """Copia de BaseTrainer.build_optimizer de Ultralytics: tres grupos de parámetros
    (pg0 sesgos, pg1 pesos con weight decay, pg2 normalización sin decay) y la regla "auto"."""
    torch = _torch()
    import torch.nn as nn
    g = [], [], []
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    for module in model.modules():
        for pname, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            if pname == "bias":
                g[2].append(p)
            elif isinstance(module, bn):
                g[1].append(p)
            else:
                g[0].append(p)
    auto = name == "auto"
    if auto:
        lr_fit = round(0.002 * 5 / (4 + nc), 6)
        name, lr, momentum = ("SGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
    if name in ("Adam", "AdamW", "NAdam", "RAdam", "Adamax"):
        opt = getattr(torch.optim, name)(g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
    elif name == "RMSProp":
        opt = torch.optim.RMSprop(g[2], lr=lr, momentum=momentum)
    elif name == "SGD":
        opt = torch.optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
    else:
        raise ValueError(f"Optimizador no soportado: {name}")
    opt.add_param_group({"params": g[0], "weight_decay": decay})
    opt.add_param_group({"params": g[1], "weight_decay": 0.0})
    print(f"optimizer: {name}(lr={lr}, momentum={momentum}) con grupos de parámetros "
          f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0)"
          + ("  [elegido por 'auto']" if auto else ""))
    return opt, name, lr, momentum, auto


class ModelEMA:
    """Media móvil exponencial de los pesos, como Ultralytics (decay 0.9999, tau 2000)."""

    def __init__(self, model, decay=0.9999, tau=2000):
        import copy
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates, self.d0, self.tau = 0, decay, tau

    def update(self, model):
        torch = _torch()
        self.updates += 1
        d = self.d0 * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        with torch.no_grad():
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def _loss_mode(model):
    """Modo entrenamiento para que SSD devuelva la pérdida, pero con BatchNorm congelado."""
    torch = _torch()
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def eval_loader(records, imgsz, batch=16, workers=2, pin=False, persistent=False):
    torch = _torch()
    return torch.utils.data.DataLoader(EvalDataset(records, imgsz), batch_size=batch, shuffle=False,
                                       num_workers=workers, collate_fn=collate, pin_memory=pin,
                                       persistent_workers=persistent and workers > 0)


def run_eval(model, loader, device, with_loss=False, amp=False):
    """Predice todo el loader (y, si se pide, calcula la pérdida de validación)."""
    torch = _torch()
    records = loader.dataset.records
    preds = {}
    tot = {"bbox_regression": 0.0, "classification": 0.0}
    nb = 0
    with torch.no_grad():
        for imgs, targets, idxs, metas in loader:
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            if with_loss:
                _loss_mode(model)
                with torch.autocast(device_type=device.type, enabled=amp):
                    ld = model(imgs, [{k: v.to(device) for k, v in t.items()} for t in targets])
                for k in tot:
                    tot[k] += float(ld[k])
                nb += 1
            model.eval()
            outs = model(imgs)
            for o, i, (rx, ry, left, top) in zip(outs, idxs, metas):
                r = records[i]
                b = o["boxes"].float().cpu().numpy().reshape(-1, 4)
                if len(b):  # deshace el letterbox -> coordenadas de la captura original
                    b[:, [0, 2]] = ((b[:, [0, 2]] - left) / rx).clip(0, r["width"])
                    b[:, [1, 3]] = ((b[:, [1, 3]] - top) / ry).clip(0, r["height"])
                preds[r["id"]] = {"boxes": b, "scores": o["scores"].float().cpu().numpy(),
                                  "labels": o["labels"].cpu().numpy().astype(np.int64)}
    model.eval()
    losses = {k: v / max(nb, 1) for k, v in tot.items()} if with_loss else None
    return preds, losses


def predict(model, records, device, imgsz, batch=16, workers=2):
    return run_eval(model, eval_loader(records, imgsz, batch, workers), device)[0]


def validate(model, records, names, device, imgsz, batch=16, workers=2, max_dets=300):
    """Equivale a model.val() de Ultralytics: predice y calcula todas las métricas."""
    return summarize(records, predict(model, records, device, imgsz, batch, workers), names, max_dets)


def fitness(map50, map5095):
    return 0.1 * map50 + 0.9 * map5095


def measure_speed(model, records, device, imgsz, n=100, warmup=10):
    """ms por captura con lote 1: letterbox, normalización, la red y la NMS (sin leer el archivo)."""
    torch = _torch()
    model.eval()
    imgs = [imread(r["file"]) for r in records[: n + warmup]]
    if not imgs:
        return float("nan")
    times = []
    with torch.no_grad():
        for k, im in enumerate(imgs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            h0, w0 = im.shape[:2]
            r = imgsz / max(h0, w0)
            x = cv2.resize(im, (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)),
                           interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
            x = letterbox_np(x, imgsz)[0]
            x = torch.from_numpy(np.ascontiguousarray(x[:, :, ::-1])).permute(2, 0, 1).float().div_(255).to(device)
            model([x])
            if device.type == "cuda":
                torch.cuda.synchronize()
            if k >= min(warmup, len(imgs) - 1):
                times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


def model_size(model):
    torch = _torch()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2 ** 20, sum(p.numel() for p in model.parameters())


def save_ckpt(path, model, meta):
    torch = _torch()
    torch.save({"model": model.state_dict(), **meta}, path)


def load_model(path, device=None):
    """Carga best.pt o last.pt. Devuelve (modelo en eval, checkpoint con names, hp y escalas)."""
    torch = _torch()
    device = select_device(device) if not hasattr(device, "type") else device
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(path, map_location="cpu")
    hp = ck["hp"]
    model = build_model(ck["arch"], len(ck["names"]) + 1, hp["imgsz"], ck["scales"], pretrained=False,
                        nms=hp.get("iou", 0.7), max_det=hp.get("max_det", 300))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def train(data, hp=None, arch="ssdlite", project="runs_ssd", name="exp", exist_ok=True, scales=None,
          yolo_args=None):
    """Entrena como Ultralytics y devuelve la carpeta del run (weights/best.pt, results.csv,
    args.yaml, train_batch0.jpg). hp acepta el mismo diccionario de hiperparámetros que el
    cuaderno de YOLO; las claves propias de YOLO se informan y se ignoran."""
    torch = _torch()
    hp, ignored = resolve_hparams(hp, yolo_args)
    if ignored:
        print("Hiperparámetros propios de YOLO que SSD no usa:", ", ".join(sorted(ignored)))
    init_seeds(hp["seed"], hp["deterministic"])
    device = select_device(hp["device"])

    save_dir = Path(project) / name
    if save_dir.exists() and not exist_ok:
        raise FileExistsError(save_dir)
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)

    tr, names = build_records(data, "train")
    va, names_v = build_records(data, "val")
    assert names == names_v, "Las clases de train y val no coinciden"
    nc = len(names)
    print(f"Clases ({nc}): {names}")
    print(f"train: {len(tr)} imágenes, {sum(len(r['boxes']) for r in tr)} cajas | "
          f"val: {len(va)} imágenes, {sum(len(r['boxes']) for r in va)} cajas")

    imgsz, batch, epochs, nbs = hp["imgsz"], hp["batch"], hp["epochs"], hp["nbs"]
    scales = list(scales) if scales else anchor_scales_from_data(tr)
    if arch == "ssdlite_s8":
        print(f"Anclas: pasos {list(S8_STRIDES)}, lado = paso x {list(S8_MULTS)}, proporciones {list(S8_RATIOS)}, "
              f"asignación con IoU {S8_MATCH_IOU}")
    else:
        print(f"Escalas de anclas: {scales}")
    model = build_model(arch, nc + 1, imgsz, scales, pretrained=True, nms=hp["iou"], max_det=hp["max_det"]).to(device)

    pin = device.type == "cuda"
    train_ds = TrainDataset(tr, imgsz, hp)
    g = torch.Generator(); g.manual_seed(hp["seed"])

    # Los procesos de carga se crean una sola vez y quedan vivos todo el entrenamiento, como en
    # Ultralytics. En Windows crearlos en cada época cuesta varios segundos por proceso.
    def train_loader():
        return torch.utils.data.DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=hp["workers"],
                                           collate_fn=collate, worker_init_fn=_worker_init, generator=g,
                                           drop_last=False, pin_memory=pin, persistent_workers=hp["workers"] > 0)

    dl = train_loader()
    val_dl = eval_loader(va, imgsz, batch * 2, hp["workers"], pin, persistent=True)

    # --- Igual que Ultralytics ---
    nb = len(dl)
    accumulate = max(round(nbs / batch), 1)
    weight_decay = hp["weight_decay"] * batch * accumulate / nbs
    iterations = math.ceil(len(tr) / max(batch, nbs)) * epochs
    opt, opt_name, lr0, momentum, auto = build_optimizer(model, hp["optimizer"], hp["lr0"], hp["momentum"],
                                                         weight_decay, iterations, nc)
    warmup_bias_lr = 0.0 if auto else hp["warmup_bias_lr"]
    if hp["cos_lr"]:
        lf = lambda x: max((1 - math.cos(x * math.pi / epochs)) / 2, 0) * (hp["lrf"] - 1) + 1
    else:
        lf = lambda x: max(1 - x / epochs, 0) * (1.0 - hp["lrf"]) + hp["lrf"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)
    nw = max(round(hp["warmup_epochs"] * nb), 100) if hp["warmup_epochs"] > 0 else -1
    use_amp = bool(hp["amp"]) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = ModelEMA(model)

    run_args = {"arch": arch, "data": str(Path(data).resolve()), **{k: hp[k] for k in hp if k != "device"},
                "device": str(device), "optimizer_usado": opt_name, "lr0_usado": lr0, "momentum_usado": momentum,
                "weight_decay_usado": weight_decay, "accumulate": accumulate, "warmup_bias_lr_usado": warmup_bias_lr,
                "warmup_iters": nw, "amp_usado": use_amp, "escalas_anclas": scales,
                "ignorados_de_yolo": {k: str(v) for k, v in ignored.items()}}
    with open(save_dir / "args.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(run_args, f, allow_unicode=True, sort_keys=False)

    cols = ["epoch", "time", "train/box_loss", "train/cls_loss", "metrics/precision(B)", "metrics/recall(B)",
            "metrics/mAP50(B)", "metrics/mAP50-95(B)", "lr/pg0", "lr/pg1", "lr/pg2"]
    with open(save_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(cols)

    meta = {"arch": arch, "names": names, "scales": scales, "data": str(Path(data).resolve()),
            "hp": {k: hp[k] for k in hp if k != "device"}}
    if arch == "ssdlite_s8":
        meta["anclas"] = {"pasos": list(S8_STRIDES), "multiplos": list(S8_MULTS), "proporciones": list(S8_RATIOS),
                          "iou_asignacion": S8_MATCH_IOU}
    vi = max(1, int(hp["val_interval"]))
    best, best_ep, last_opt_step, t_start = -1.0, 0, -1, time.time()
    opt.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        if hp["close_mosaic"] and epoch == epochs - hp["close_mosaic"] and train_ds.mosaic:
            print("Se apaga el mosaico para las últimas", hp["close_mosaic"], "épocas")
            train_ds.mosaic = 0.0
            # Los procesos vivos guardan su propia copia del dataset, hay que recrearlos una vez
            del dl
            dl = train_loader()
        model.train()
        sums = {"bbox_regression": 0.0, "classification": 0.0}
        n_ok = 0
        for i, (imgs, targets, _, _) in enumerate(dl):
            if epoch == 0 and i == 0:
                plot_batch(imgs, targets, names, save_dir / "train_batch0.jpg")
            ni = i + nb * epoch
            if ni <= nw:  # calentamiento: lr, momentum y acumulación suben de a poco
                xi = [0, nw]
                accumulate = max(1, int(np.interp(ni, xi, [1, nbs / batch]).round()))
                for j, x in enumerate(opt.param_groups):
                    x["lr"] = np.interp(ni, xi, [warmup_bias_lr if j == 0 else 0.0, x["initial_lr"] * lf(epoch)])
                    if "momentum" in x:
                        x["momentum"] = np.interp(ni, xi, [hp["warmup_momentum"], momentum])
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                ld = model(imgs, targets)
                loss = sum(ld.values())
            if not torch.isfinite(loss):
                print(f"[aviso] pérdida no finita en la época {epoch + 1}; se salta el lote")
                continue
            scaler.scale(loss).backward()
            if ni - last_opt_step >= accumulate:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
                last_opt_step = ni
            for k in sums:
                sums[k] += ld[k].item()
            n_ok += 1
        lrs = [x["lr"] for x in opt.param_groups]
        sched.step()
        n_ok = max(n_ok, 1)

        ep = epoch + 1
        validar = ep % vi == 0 or ep == epochs
        if validar:
            # Validación con la EMA, como Ultralytics
            preds, _ = run_eval(ema.ema, val_dl, device)   # una sola pasada, sin pérdida de validación
            cm = coco_metrics(va, preds, names, hp["max_det"])
            cv = pr_f1_curves(va, preds, nc)
            valid, ci = cv["valid"], cv["i"]
            mp = float(cv["p"][valid, ci].mean()) if valid.any() else 0.0
            mr = float(cv["r"][valid, ci].mean()) if valid.any() else 0.0
            fit = fitness(cm["mAP50"], cm["mAP50_95"])
            if fit > best:
                best, best_ep = fit, ep
                save_ckpt(save_dir / "weights" / "best.pt", ema.ema, {**meta, "epoch": ep, "fitness": fit})
            metricas = [mp, mr, cm["mAP50"], cm["mAP50_95"]]
        else:
            fit, metricas = float("nan"), [float("nan")] * 4   # época sin validar: queda vacía en results.csv
        save_ckpt(save_dir / "weights" / "last.pt", ema.ema, {**meta, "epoch": ep, "fitness": fit})

        row = [ep, round(time.time() - t_start, 1), sums["bbox_regression"] / n_ok, sums["classification"] / n_ok,
               *metricas, *lrs]
        with open(save_dir / "results.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["" if isinstance(v, float) and math.isnan(v) else
                                    (f"{v:.6g}" if isinstance(v, float) else v) for v in row])
        texto = (f"val P {metricas[0]:.3f} R {metricas[1]:.3f} mAP50 {metricas[2]:.4f} mAP50-95 {metricas[3]:.4f}"
                 if validar else "sin validar")
        print(f"[{ep:>3}/{epochs}] box {row[2]:.3f} cls {row[3]:.3f} | {texto} | {row[1] / 60:.1f} min"
              + ("  *mejor*" if validar and best_ep == ep else ""))
        if validar and hp["patience"] and ep - best_ep >= hp["patience"]:
            print(f"Parada temprana: {hp['patience']} épocas sin mejorar (mejor época: {best_ep}).")
            break

    print(f"\n{ep} épocas en {(time.time() - t_start) / 3600:.3f} horas. Mejor época: {best_ep}  "
          f"fitness {best:.4f}  ->  {save_dir / 'weights' / 'best.pt'}")
    return save_dir


# ----------------------------------------------------------------------------------
# Consola
# ----------------------------------------------------------------------------------

def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def cmd_train(args):
    train(args.data, _parse_set(args.set), arch=args.arch, project=args.project,
          name=args.name or f"{args.arch}_ui", yolo_args=args.yolo_args)


def cmd_test(args):
    """Evalúa una partición y guarda metrics_<split>.json, per_class_<split>.csv y
    preds_<split>.json (los que usa calificador.py). El umbral por clase se elige en val."""
    device = select_device(args.device)
    model, ck = load_model(args.weights, device)
    names, hp = ck["names"], ck["hp"]
    data = args.data or ck.get("data")
    if data is None:
        raise ValueError("Indica --data")
    out = Path(args.out) if args.out else Path(args.weights).parent.parent
    batch = args.batch or hp.get("batch", 16)
    recs, names_s = build_records(data, args.split)
    assert names_s == names, "Las clases del checkpoint y del dataset no coinciden"
    if args.split != "val":
        va, _ = build_records(data, "val")
        thrs = best_conf_per_class(va, predict(model, va, device, hp["imgsz"], batch, args.workers), len(names))
    else:
        thrs = None
    preds = predict(model, recs, device, hp["imgsz"], batch, args.workers)
    if thrs is None:
        thrs = best_conf_per_class(recs, preds, len(names))
    cm = coco_metrics(recs, preds, names, hp.get("max_det", 300))
    rows = prf_report(recs, preds, names, thrs)
    ms = measure_speed(model, recs, device, hp["imgsz"])
    mb, npar = model_size(model)
    extra = {"ms_per_image": round(ms, 2), "device": str(device), "model_MB": round(mb, 2),
             "params_M": round(npar / 1e6, 3), "epoch": ck.get("epoch"), "weights": str(args.weights)}
    write_report(out, args.split, cm, rows, extra)
    with open(out / f"preds_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(preds_to_coco(preds), f)
    print(f"Resultados en {out}")


def cmd_evalpreds(args):
    """Evalúa predicciones externas (p. ej. YOLO con save_json=True) con este mismo código."""
    recs, names = build_records(args.data, args.split)
    with open(args.preds, "r", encoding="utf-8") as f:
        preds = coco_to_preds(json.load(f))
    if args.val_preds:
        va, _ = build_records(args.data, "val")
        with open(args.val_preds, "r", encoding="utf-8") as f:
            thrs = best_conf_per_class(va, coco_to_preds(json.load(f)), len(names))
    else:
        thrs = [args.conf] * (len(names) + 1)
    if not ({r["id"] for r in recs} & set(preds)):
        print("[aviso] ningún image_id del JSON coincide con los nombres de las imágenes de la partición")
    cm = coco_metrics(recs, preds, names)
    rows = prf_report(recs, preds, names, thrs)
    write_report(args.out, f"{args.split}_{Path(args.preds).stem}", cm, rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="SSD para UI de videojuegos")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True, help="data.yaml (el mismo de YOLO)")
    t.add_argument("--yolo-args", default=None, help="args.yaml de un run de YOLO: copia sus hiperparámetros")
    t.add_argument("--set", nargs="*", default=None, help="cambios puntuales, p. ej. epochs=150 imgsz=1024")
    t.add_argument("--arch", choices=["ssdlite_s8", "ssdlite", "vgg16"], default="ssdlite_s8")
    t.add_argument("--project", default="runs_ssd")
    t.add_argument("--name", default=None)

    e = sub.add_parser("test")
    e.add_argument("--weights", required=True)
    e.add_argument("--data", default=None)
    e.add_argument("--split", default="test")
    e.add_argument("--out", default=None)
    e.add_argument("--batch", type=int, default=None)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--device", default="")

    p = sub.add_parser("evalpreds")
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--preds", required=True, help="JSON COCO de predicciones (p. ej. de YOLO)")
    p.add_argument("--val-preds", default=None, help="predicciones en val para elegir el umbral por clase")
    p.add_argument("--conf", type=float, default=0.25, help="umbral fijo si no hay --val-preds")
    p.add_argument("--out", default="runs_eval")

    args = ap.parse_args(argv)
    {"train": cmd_train, "test": cmd_test, "evalpreds": cmd_evalpreds}[args.cmd](args)


if __name__ == "__main__":
    main()