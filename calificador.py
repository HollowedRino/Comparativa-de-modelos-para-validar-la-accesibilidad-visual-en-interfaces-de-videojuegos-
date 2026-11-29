"""

Resultado por criterio de WCAG 2.2, uno por columna (como Ara y Sik-Lanyi, 2025;
Kumar et al., 2025; López-Gil y Pereira, 2026):
  c1_4_3   Contraste mínimo (AA)          texto normal >= 4,5:1; texto grande >= 3:1
  c1_4_6   Contraste mejorado (AAA)       texto normal >= 7:1;   texto grande >= 4,5:1
  c1_4_11  Contraste no textual (AA)      >= 3:1
  c1_4_12  Espaciado de texto (AA)        interlineado >= 1,5; letras >= 0,12; palabras >= 0,16
  c1_4_8   Presentación visual (AAA)      interlineado >= 1,5; <= 80 caracteres por línea
  c2_5_8   Tamaño de objetivo mínimo (AA) lado >= 24 px o excepción de espaciado
  c2_5_5   Tamaño de objetivo (AAA)       lado >= 44 px
Cada criterio sale como:
  pasa  = se midió y cumple
  falla = se midió y no cumple
  NA    = no aplica: no hay nada que medir (sin elementos de ese tipo en la captura, o en
          1.4.12 y 1.4.8 ninguna de sus condiciones aplica, p. ej. un texto de un carácter)
  ND    = no determinable (Cannot Tell): había algo que medir y no se pudo (EasyOCR no leyó
          texto, caja demasiado pequeña, espaciado que no cuadra con el OCR)
En 1.4.12 y 1.4.8 cada condición se reporta aparte (cumple / no cumple / NA / ND). El
criterio pasa si cumplen todas las condiciones que aplican; una condición que no aplica no
cuenta
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ssd_train import build_records, coco_to_preds


REF_H = 1080  # altura de referencia

# Qué hace cada clase. Los nombres se comparan en minúsculas.
TEXT_CLASSES = {"text", "texto"}
# Barra: status bar, slider y scrollbar se anotan ahora como una sola clase "bar".
BAR_CLASSES = {"bar", "barra", "status bar", "indicador de estado", "slider", "scrollbar"}
NONTEXT_CLASSES = {  # 1.4.11 (solo contraste, 3:1). Ícono, imagen, indicación de botón y
    # barra reciben exactamente la misma regla; botón y control también la reciben.
    "icon", "ícono", "icono", "image", "imagen", "button prompt", "indicación de botón",
    "indicacion de boton", "button", "botón", "boton", "control",
    "switches", "dropdown", "item wheels", "crosshair", "hotbar",
} | BAR_CLASSES
TARGET_CLASSES = {  # 2.5.8 / 2.5.5. Solo lo que se pulsa. Ícono, imagen, indicación de botón
    # y barra NO están: para ellos solo aplica la regla de contraste 1.4.11.
    "button", "botón", "boton", "control", "switches", "dropdown",
}
CONTAINER_CLASSES = {"fondo", "grupo", "background", "group"}  # no se califican
CONTAINER_MIN_COVER = 0.8  # fracción del área de un elemento que debe caer dentro del
                           # contenedor para considerarlo parte de él

# Contraste de texto: umbral mínimo según el tamaño (normal, grande)
LARGE_TEXT_PX = 24
CUT_1_4_3 = {"normal": 4.5, "grande": 3.0}   # AA
CUT_1_4_6 = {"normal": 7.0, "grande": 4.5}   # AAA
CUT_NONTEXT = 3.0                 # 1.4.11
LINE_HEIGHT_MIN = 1.5             # 1.4.12 y 1.4.8
LETTER_SPACING_MIN = 0.12         # 1.4.12
WORD_SPACING_MIN = 0.16           # 1.4.12
MAX_CHARS_PER_LINE = 80           # 1.4.8
TARGET_MIN, TARGET_ENH = 24, 44   # 2.5.8 y 2.5.5 (px a 1080)

NONTEXT_PAD = 4          # px (a 1080) que se agregan alrededor de un elemento no textual para
                         # incluir su entorno, porque 1.4.11 compara con los colores vecinos
FONT_SIZE_FACTOR = 1.0   # ajuste global extra sobre la estimación del tamaño de letra (1.0 = ninguno)
# Tamaño de letra desde la tinta. WCAG usa el tamaño de letra (la caja tipográfica completa),
# pero en la captura solo se ve la tinta, cuya altura depende de qué letras hay en la línea.
# Con el texto que lee EasyOCR se sabe qué parte de la caja ocupa la tinta y se corrige.
# Proporciones respecto del tamaño de letra, tomadas de una fuente sans serif típica (Arial):
CAP_H = 0.72    # altura de mayúsculas, números y letras con asta (b, d, f, h, k, l, t)
X_H = 0.52      # altura de la "x" (minúsculas sin asta)
DESC_H = 0.21   # parte que baja de la línea base (g, j, p, q, y)
TALL_LOWER = set("bdfhklt") | set("áéíóúàèìòùâêîôûäëïöüñ")   # minúsculas que suben de la x
DESC_CHARS = set("gjpqyç")
OCR_MIN_CONF = 0.3

CRITERIA = ["c1_4_3", "c1_4_6", "c1_4_11", "c1_4_12", "c1_4_8", "c2_5_8", "c2_5_5"]
TEXT_CRITERIA = ("c1_4_3", "c1_4_6", "c1_4_12", "c1_4_8")
PASS, FAIL = "pasa", "falla"
ND = "ND"
NA = "NA"
SUBCHECKS = {"c1_4_12": ["interlineado", "letras", "palabras"], "c1_4_8": ["interlineado", "caracteres"]}
SUB_LABEL = {True: "cumple", False: "no cumple", "na": NA, "nd": ND}


# Color y contraste

def relative_luminance(rgb):
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def contrast_ratio(c1, c2):
    l1, l2 = float(relative_luminance(c1)), float(relative_luminance(c2))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def kmeans2(region, iters=25, max_px=40000, seed=0):
    """k-medias con k=2 sobre los colores de la región. Arranca desde los píxeles más
    oscuros y más claros (resultado determinista). Devuelve el color del grupo menor
    (texto/símbolo), el del mayor (fondo) y la máscara del grupo menor.
    Cada color es la MEDIANA de su grupo, para que los bordes suavizados no lo diluyan."""
    X = region.reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), max_px, replace=False)] if len(X) > max_px else X
    lum = relative_luminance(S)
    c = np.stack([S[lum <= np.percentile(lum, 5)].mean(0), S[lum >= np.percentile(lum, 95)].mean(0)])
    for _ in range(iters):
        lab = ((S[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.stack([S[lab == k].mean(0) if (lab == k).any() else c[k] for k in range(2)])
        done = np.abs(new - c).max() < 0.5
        c = new
        if done:
            break
    lab = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
    counts = np.bincount(lab, minlength=2)
    if counts.min() == 0:  # región de un solo color
        col = np.median(X, 0)
        return col, col, np.zeros(region.shape[:2], bool)
    fg = int(counts.argmin())
    colors = [np.median(X[lab == k], 0) for k in range(2)]
    return colors[fg], colors[1 - fg], (lab == fg).reshape(region.shape[:2])


# OCR


class EasyOCRLines:
    """Devuelve las líneas que EasyOCR encuentra en un recorte: [(x1, y1, x2, y2, texto)]
    en coordenadas del recorte original."""

    def __init__(self, langs=("en",), gpu=True):
        import easyocr
        self.reader = easyocr.Reader(list(langs), gpu=gpu, verbose=False)

    def __call__(self, crop):
        h, w = crop.shape[:2]
        f = min(4.0, 48.0 / h) if h < 48 else 1.0     # agranda el texto chico para el OCR
        img = crop if f == 1.0 else np.array(Image.fromarray(crop).resize((round(w * f), round(h * f)), Image.LANCZOS))
        pad = 8                                        # margen: el detector de EasyOCR falla pegado al borde
        img = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        res = self.reader.readtext(np.ascontiguousarray(img[:, :, ::-1]), detail=1, paragraph=False, min_size=5)
        out = []
        for pts, txt, conf in res:
            if conf < OCR_MIN_CONF or not txt.strip():
                continue
            p = (np.array(pts, dtype=np.float64) - pad) / f
            x1, y1 = np.clip(p.min(0), 0, [w, h]).astype(int)
            x2, y2 = np.clip(np.ceil(p.max(0)), 0, [w, h]).astype(int)
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                out.append((int(x1), int(y1), int(x2), int(y2), txt.strip()))
        return out


# Medidas de texto

def gaps_between_ink(occupied):
    """Anchos de los huecos sin tinta entre la primera y la última columna con tinta."""
    idx = np.flatnonzero(occupied)
    if len(idx) < 2:
        return []
    gaps, w = [], 0
    for v in occupied[idx[0]: idx[-1] + 1]:
        if not v:
            w += 1
        elif w:
            gaps.append(w)
            w = 0
    return gaps


def ink_fraction(text):
    """Fracción del tamaño de letra que ocupa la tinta de una línea, según sus caracteres.
    'PAUSA' -> 0,72; 'menu' -> 0,52; 'Ajustes' -> 0,93; 'mapa' -> 0,73."""
    chars = [c for c in text if c.isalnum()]
    if not chars:
        return CAP_H
    tall = any(c.isupper() or c.isdigit() or c in TALL_LOWER for c in chars)
    desc = any(c in DESC_CHARS for c in chars)
    return (CAP_H if tall else X_H) + (DESC_H if desc else 0.0)


def measure_text(mask, ocr_lines):
    """Mide el texto con la máscara del grupo menor (tinta) y las líneas de EasyOCR.
    Todas las razones se expresan respecto del tamaño de fuente estimado, así que no
    dependen de la resolución. Devuelve None si no hay líneas medibles."""
    lines = []
    for x1, y1, x2, y2, txt in ocr_lines:
        m = mask[y1:y2, x1:x2]
        if m.size == 0:
            continue
        # Fila con tinta: basta un poco de tinta, para no perder las astas de una sola letra
        # (una "l" en una línea larga ocupa muy pocas columnas).
        rows = m.sum(1) >= max(1, 0.005 * m.shape[1])
        if rows.sum() < 3:
            continue
        r = np.flatnonzero(rows)
        top, bot = int(r[0]), int(r[-1])
        band = m[top: bot + 1]
        gaps = sorted(gaps_between_ink(band.any(0)), reverse=True)
        n_spaces = len(txt.split()) - 1
        # Los n huecos más anchos son los espacios entre palabras (n = espacios que leyó el OCR);
        # el resto son espacios entre letras.
        words = gaps[:n_spaces] if n_spaces > 0 and len(gaps) >= n_spaces else []
        letters = gaps[n_spaces:] if n_spaces > 0 and len(gaps) >= n_spaces else (gaps if n_spaces == 0 else [])
        ink_h = bot - top + 1
        lines.append({"cy": y1 + (top + bot) / 2, "ink": ink_h,
                      "h": ink_h / ink_fraction(txt) * FONT_SIZE_FACTOR, "text": txt,
                      "letters": letters, "words": words, "n_spaces": n_spaces,
                      "n_chars": len(txt.replace(" ", ""))})
    if not lines:
        return None

    font = float(np.median([l["h"] for l in lines]))

    # Juntar trozos de OCR que están en la misma fila
    lines.sort(key=lambda l: l["cy"])
    rows = [[lines[0]]]
    for l in lines[1:]:
        if abs(l["cy"] - rows[-1][-1]["cy"]) < 0.5 * font:
            rows[-1].append(l)
        else:
            rows.append([l])
    row_cy = [float(np.mean([l["cy"] for l in r])) for r in rows]
    row_chars = [len(" ".join(l["text"] for l in r)) for r in rows]

    out = {"font_px": font, "ink_px": float(np.median([l["ink"] for l in lines])),
           "n_lines": len(rows), "max_chars": max(row_chars),
           "text": " | ".join(" ".join(l["text"] for l in r) for r in rows)}

    # Interlineado: distancia entre centros de filas / tamaño de fuente
    out["line_ratio"] = float(np.median(np.diff(row_cy)) / font) if len(rows) >= 2 else "na"

    letters = [g for l in lines for g in l["letters"]]
    total_chars = sum(l["n_chars"] for l in lines)
    if letters:
        out["letter_ratio"] = float(np.median(letters) / font)
    else:
        out["letter_ratio"] = "na" if total_chars <= 1 else "nd"

    words = [g for l in lines for g in l["words"]]
    if words:
        out["word_ratio"] = float(np.median(words) / font)
    else:
        out["word_ratio"] = "na" if all(l["n_spaces"] == 0 for l in lines) else "nd"
    return out


def check(value, minimum):
    """True/False si se pudo medir; 'na' si no aplica; 'nd' si no se pudo."""
    if isinstance(value, str):
        return value
    return value >= minimum


def verdict(checks):
    """Resultado de un criterio con varias condiciones. Las 'na' no cuentan.
    Falla si alguna que aplica no se cumple; ND si alguna que aplica no se pudo medir;
    NA si ninguna aplica; pasa en otro caso. Devuelve (resultado, n_aplican)."""
    applicable = [c for c in checks if c != "na"]
    if not applicable:
        return NA, 0
    if any(c is False for c in applicable):
        return FAIL, len(applicable)
    if any(c == "nd" for c in applicable):
        return ND, len(applicable)
    return PASS, len(applicable)


def pass_fail(ok):
    return PASS if ok else FAIL


def text_size(font_px_ref):
    return "grande" if font_px_ref >= LARGE_TEXT_PX else "normal"


# Tamaño de objetivo

def box_distance(a, b):
    dx = max(0.0, b[0] - a[2], a[0] - b[2])
    dy = max(0.0, b[1] - a[3], a[1] - b[3])
    return float(np.hypot(dx, dy))


def score_targets(boxes, groups=None):
    """boxes: cajas de objetivos en px a 1080. Devuelve (2.5.8, 2.5.5, lado, más cercano).
    2.5.8 pasa si el lado menor >= 24, o si un círculo de 24 px centrado en él no toca otro
    objetivo ni el círculo de otro objetivo pequeño (excepción de espaciado del 2.5.8).
    2.5.5 pasa si el lado menor >= 44.
    groups: contenedor de cada objetivo (None = fuera de todo contenedor). Un objetivo solo
    se compara con los objetivos que comparten su contenedor."""
    n = len(boxes)
    groups = groups if groups is not None else [None] * n
    sides = [min(b[2] - b[0], b[3] - b[1]) for b in boxes]
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    small = [s < TARGET_MIN for s in sides]
    r = TARGET_MIN / 2
    out = []
    for i in range(n):
        others = [j for j in range(n) if j != i and groups[j] == groups[i]]
        nearest = min((box_distance(boxes[i], boxes[j]) for j in others), default=float("inf"))
        if sides[i] >= TARGET_MIN:
            ok_min = True
        else:
            cx, cy = centers[i]
            touches = False
            for j in others:
                b = boxes[j]
                # distancia del centro del círculo a la caja j
                dx = max(b[0] - cx, 0, cx - b[2]); dy = max(b[1] - cy, 0, cy - b[3])
                if np.hypot(dx, dy) < r:
                    touches = True; break
                if small[j] and np.hypot(cx - centers[j][0], cy - centers[j][1]) < 2 * r:
                    touches = True; break
            ok_min = not touches
        out.append((pass_fail(ok_min), pass_fail(sides[i] >= TARGET_ENH), sides[i], nearest))
    return out


# Calificación de una captura

def role_of(name):
    n = name.lower().strip()
    return n in TEXT_CLASSES, n in NONTEXT_CLASSES, n in TARGET_CLASSES


def is_container(name):
    return name.lower().strip() in CONTAINER_CLASSES


def assign_containers(dets, names):
    """Para cada detección devuelve el índice del contenedor (fondo o grupo) más pequeño que
    la contiene, o None. Un elemento está dentro si al menos CONTAINER_MIN_COVER de su área
    cae dentro de la caja del contenedor. Los contenedores también se anidan entre sí."""
    boxes = [d[:4] for d in dets]
    conts = [k for k, d in enumerate(dets) if is_container(names[d[4] - 1])]
    area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    out = []
    for i, b in enumerate(boxes):
        best, best_a = None, float("inf")
        ab = area(b)
        for k in conts:
            if k == i:
                continue
            c = boxes[k]
            inter = max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
            ac = area(c)
            if ab > 0 and inter / ab >= CONTAINER_MIN_COVER and ac > ab and ac < best_a:
                best, best_a = k, ac
        out.append(best)
    return out


def grade_image(img, dets, names, ocr):
    """img: array RGB (H, W, 3). dets: lista de (x1, y1, x2, y2, label 1..C, score).
    Devuelve la lista de elementos con sus medidas y notas."""
    H, W = img.shape[:2]
    s = REF_H / H
    elements, targets = [], []
    container = assign_containers(dets, names)
    for k, (x1, y1, x2, y2, lab, conf) in enumerate(dets):
        cls = names[lab - 1]
        is_text, is_nontext, is_target = role_of(cls)
        e = {"elem": k, "class": cls, "conf": round(float(conf), 4),
             "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
             "container": "" if container[k] is None else container[k]}
        for c in CRITERIA:
            e[c] = ""  # vacío = el criterio no aplica a esta clase
        xi1, yi1 = int(np.floor(max(0, x1))), int(np.floor(max(0, y1)))
        xi2, yi2 = int(np.ceil(min(W, x2))), int(np.ceil(min(H, y2)))

        if is_text:
            crop = img[yi1:yi2, xi1:xi2]
            if crop.shape[0] < 3 or crop.shape[1] < 3:
                for c in TEXT_CRITERIA:
                    e[c] = ND
                e["nota"] = "caja muy pequeña"
            else:
                fg, bg, mask = kmeans2(crop)
                ratio = contrast_ratio(fg, bg)
                e.update(contrast=round(ratio, 3), fg=",".join(map(str, np.round(fg).astype(int))),
                         bg=",".join(map(str, np.round(bg).astype(int))))
                t = measure_text(mask, ocr(crop))
                if t is None:
                    # Regla del cap. 4: si EasyOCR no encuentra texto, es no determinable
                    for c in TEXT_CRITERIA:
                        e[c] = ND
                    e["nota"] = "OCR sin texto"
                else:
                    font_ref = t["font_px"] * s
                    e.update(ocr_text=t["text"], font_px_1080=round(font_ref, 1),
                             ink_px_1080=round(t["ink_px"] * s, 1), n_lines=t["n_lines"],
                             max_chars=t["max_chars"],
                             line_ratio=t["line_ratio"] if isinstance(t["line_ratio"], str) else round(t["line_ratio"], 3),
                             letter_ratio=t["letter_ratio"] if isinstance(t["letter_ratio"], str) else round(t["letter_ratio"], 3),
                             word_ratio=t["word_ratio"] if isinstance(t["word_ratio"], str) else round(t["word_ratio"], 3))
                    size = text_size(font_ref)
                    e["tamano_texto"] = size
                    e["c1_4_3"] = pass_fail(ratio >= CUT_1_4_3[size])
                    e["c1_4_6"] = pass_fail(ratio >= CUT_1_4_6[size])
                    line_ok = check(t["line_ratio"], LINE_HEIGHT_MIN)
                    sub = {"c1_4_12": [line_ok, check(t["letter_ratio"], LETTER_SPACING_MIN),
                                       check(t["word_ratio"], WORD_SPACING_MIN)],
                           "c1_4_8": [line_ok, t["max_chars"] <= MAX_CHARS_PER_LINE]}
                    for c, checks in sub.items():
                        e[c], e[c + "_aplican"] = verdict(checks)
                        for name, v in zip(SUBCHECKS[c], checks):
                            e[f"{c}_{name}"] = SUB_LABEL[v]

        if is_nontext:
            p = int(round(NONTEXT_PAD / s))
            crop = img[max(0, yi1 - p): min(H, yi2 + p), max(0, xi1 - p): min(W, xi2 + p)]
            if crop.shape[0] < 3 or crop.shape[1] < 3:
                e["c1_4_11"] = ND
                e["nota"] = "caja muy pequeña"
            else:
                fg, bg, _ = kmeans2(crop)
                ratio = contrast_ratio(fg, bg)
                e.update(contrast=round(ratio, 3), fg=",".join(map(str, np.round(fg).astype(int))),
                         bg=",".join(map(str, np.round(bg).astype(int))))
                e["c1_4_11"] = pass_fail(ratio >= CUT_NONTEXT)

        if is_target:
            targets.append((len(elements), [x1 * s, y1 * s, x2 * s, y2 * s], container[k]))
        elements.append(e)

    scored = score_targets([b for _, b, _ in targets], [g for _, _, g in targets])
    for (i, _, _), (v_min, v_enh, side, nearest) in zip(targets, scored):
        elements[i]["c2_5_8"] = v_min
        elements[i]["c2_5_5"] = v_enh
        elements[i]["target_side_1080"] = round(side, 1)
        elements[i]["nearest_target_1080"] = round(nearest, 1) if np.isfinite(nearest) else ""
    return elements


IOU_MATCH = 0.5   # IoU mínimo para que una predicción cuente como la misma caja anotada


def iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_annotations(dets, gt_boxes, gt_labels):
    """Empareja predicciones con cajas anotadas (misma clase, IoU >= IOU_MATCH, de mayor a menor
    confianza, cada anotación una sola vez). Devuelve (índices de anotaciones encontradas,
    índices de predicciones sin pareja)."""
    order = sorted(range(len(dets)), key=lambda k: -dets[k][5])
    used, extra = set(), []
    for k in order:
        best, best_iou = None, IOU_MATCH
        for g, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
            if g in used or int(gl) != dets[k][4]:
                continue
            v = iou(dets[k][:4], gb)
            if v >= best_iou:
                best, best_iou = g, v
        if best is None:
            extra.append(k)
        else:
            used.add(best)
    return used, extra


def nd_reason(e):
    """Motivo por el que el calificador no pudo medir la caja (vacío si se midió todo)."""
    if e.get("nota"):
        return e["nota"]
    if any(e.get(f"{c}_{n}") == ND for c in SUBCHECKS for n in SUBCHECKS[c]):
        return "espaciado no medible"
    return ""


def per_image(image_id, elements, names, gt_boxes, gt_labels, found, extra):
    """Una fila por captura: cajas por tipo, cajas que el detector omitió o agregó, cajas que el
    calificador no pudo medir (con su motivo) y, por criterio, cuántas cajas pasan, fallan,
    son ND o NA."""
    row = {"image": image_id, "cajas": len(elements)}
    roles = [role_of(e["class"]) for e in elements]
    row["cajas_texto"] = sum(r[0] for r in roles)
    row["cajas_no_texto"] = sum(r[1] for r in roles)
    row["cajas_objetivo"] = sum(r[2] for r in roles)
    row["cajas_contenedor"] = sum(is_container(e["class"]) for e in elements)
    # Detector frente a las anotaciones
    row["anotadas"] = len(gt_boxes)
    row["encontradas"] = len(found)
    omitted = [names[int(gt_labels[g]) - 1] for g in range(len(gt_boxes)) if g not in found]
    row["omitidas_detector"] = len(omitted)
    row["omitidas_texto"] = sum(role_of(n)[0] for n in omitted)
    row["omitidas_no_texto"] = sum(role_of(n)[1] for n in omitted)
    row["sobrantes_detector"] = len(extra)
    # Cajas que el calificador no pudo medir
    reasons = [nd_reason(e) for e in elements]
    row["cajas_nd"] = sum(1 for r in reasons if r)
    for r in ("OCR sin texto", "caja muy pequeña", "espaciado no medible"):
        row["nd_" + r.replace(" ", "_").replace("ñ", "n")] = reasons.count(r)
    # Por criterio, conteo de cajas
    for c in CRITERIA:
        vals = [e[c] for e in elements]
        for k, v in (("pasa", PASS), ("falla", FAIL), ("nd", ND), ("na", NA)):
            row[f"{c}_{k}"] = vals.count(v)
    return row


def aggregate(elements):
    """Resultado de la captura por criterio: falla si algún elemento falla (en WCAG basta un
    elemento que no cumpla); pasa si ninguno falla y al menos uno pasa; ND si hay elementos
    a los que aplica pero ninguno se pudo medir; NA si no hay elementos a los que aplique."""
    out = {}
    for c in CRITERIA:
        vals = [e[c] for e in elements if e[c] != ""]
        n = {k: vals.count(v) for k, v in (("pasa", PASS), ("falla", FAIL), ("nd", ND), ("na", NA))}
        if n["falla"]:
            out[c], out[c + "_motivo"] = FAIL, ""
        elif n["pasa"]:
            out[c], out[c + "_motivo"] = PASS, ""
        elif n["nd"]:
            out[c], out[c + "_motivo"] = ND, "no_medible"
        elif n["na"]:
            out[c], out[c + "_motivo"] = NA, "no_aplica"
        else:
            out[c], out[c + "_motivo"] = NA, "sin_elementos"
        for k, v in n.items():
            out[f"{c}_{k}"] = v
    return out


def draw(img, elements, path):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for e in elements:
        res = [e[c] for c in CRITERIA if e[c] in (PASS, FAIL)]
        # rojo = falla algún criterio; verde = pasa todos los que se midieron; gris = sin resultado
        col = (150, 150, 150) if not res else (220, 40, 40) if FAIL in res else (40, 190, 60)
        d.rectangle([e["x1"], e["y1"], e["x2"], e["y2"]], outline=col, width=2)
        tag = e["class"] + (f" {e['contrast']:.1f}:1" if "contrast" in e else "")
        d.text((e["x1"] + 2, max(0, e["y1"] - 11)), tag, fill=col)
    im.save(path)


# Programa

def main(argv=None):
    ap = argparse.ArgumentParser(description="Calificador de accesibilidad visual (tentativo)")
    ap.add_argument("--data", required=True, help="data.yaml (el mismo de YOLO/SSD)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", default=None, help="JSON COCO de predicciones. Sin esto usa las cajas anotadas")
    ap.add_argument("--conf", type=float, default=0.25, help="umbral de confianza fijo")
    ap.add_argument("--conf-json", default=None, help="metrics_*.json con el umbral por clase elegido en val")
    ap.add_argument("--langs", nargs="+", default=["en"], help="idiomas de EasyOCR, p. ej. en es")
    ap.add_argument("--cpu", action="store_true", help="EasyOCR sin GPU")
    ap.add_argument("--viz", action="store_true", help="guarda las capturas con las cajas coloreadas")
    ap.add_argument("--out", default="calificacion")
    args = ap.parse_args(argv)

    records, names = build_records(args.data, args.split)
    unknown = [n for n in names if not any(role_of(n)) and not is_container(n)]
    if unknown:
        print(f"[aviso] clases sin rol en el calificador (se ignoran): {unknown}", file=sys.stderr)

    thr = {n: args.conf for n in names}
    if args.conf_json:
        with open(args.conf_json, "r", encoding="utf-8") as f:
            for pc in json.load(f)["per_class"]:
                if pc["class"] in thr and pc.get("conf") is not None:
                    thr[pc["class"]] = float(pc["conf"])

    if args.preds:
        with open(args.preds, "r", encoding="utf-8") as f:
            preds = coco_to_preds(json.load(f))
        source = Path(args.preds).name
    else:
        preds = {r["id"]: {"boxes": r["boxes"], "scores": np.ones(len(r["boxes"]), np.float32),
                           "labels": r["labels"]} for r in records}
        source = "cajas anotadas (oráculo)"
    print(f"Fuente de cajas: {source} | {len(records)} capturas")

    ocr = EasyOCRLines(args.langs, gpu=not args.cpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.viz:
        (out / "viz").mkdir(exist_ok=True)

    all_elems, captures, images, omitted_rows = [], [], [], []
    for i, r in enumerate(records, 1):
        with Image.open(r["file"]) as im:
            img = np.array(im.convert("RGB"))
        p = preds.get(r["id"])
        dets = []
        if p is not None:
            for b, sc, lab in zip(p["boxes"], p["scores"], p["labels"]):
                if 1 <= lab <= len(names) and sc >= thr[names[lab - 1]]:
                    dets.append((*map(float, b), int(lab), float(sc)))
        elems = grade_image(img, dets, names, ocr)
        gt_b, gt_l = r["boxes"], r["labels"]
        if args.preds:
            found, extra = match_annotations(dets, gt_b, gt_l)
        else:
            found, extra = set(range(len(gt_b))), []
        for e, reason in zip(elems, map(nd_reason, elems)):
            e["nd_motivo"] = reason
        images.append(per_image(r["id"], elems, names, gt_b, gt_l, found, extra))
        for g in range(len(gt_b)):
            if g not in found:
                x1, y1, x2, y2 = map(float, gt_b[g])
                omitted_rows.append({"image": r["id"], "class": names[int(gt_l[g]) - 1],
                                     "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
        for e in elems:
            all_elems.append({"image": r["id"], **e})
        captures.append({"image": r["id"], "n_elements": len(elems), **aggregate(elems)})
        if args.viz:
            draw(img, elems, out / "viz" / f"{r['id']}.png")
        print(f"[{i}/{len(records)}] {r['id']}: " +
              "  ".join(f"{c}={captures[-1][c]}" for c in CRITERIA))

    elem_cols = ["image", "elem", "class", "conf", "x1", "y1", "x2", "y2", "container", "contrast", "fg", "bg",
                 "ocr_text", "ink_px_1080", "font_px_1080", "n_lines", "max_chars", "line_ratio", "letter_ratio",
                 "word_ratio", "tamano_texto", "target_side_1080", "nearest_target_1080", *CRITERIA,
                 *[f"{c}_{n}" for c in SUBCHECKS for n in SUBCHECKS[c]], *[f"{c}_aplican" for c in SUBCHECKS],
                 "nota", "nd_motivo"]
    with open(out / "elementos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=elem_cols, extrasaction="ignore")
        w.writeheader(); w.writerows(all_elems)
    with open(out / "por_imagen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(images[0].keys()) if images else ["image"])
        w.writeheader(); w.writerows(images)
    with open(out / "omitidas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "class", "x1", "y1", "x2", "y2"])
        w.writeheader(); w.writerows(omitted_rows)
    cap_cols = ["image", "n_elements"] + [k for c in CRITERIA for k in
                                          (c, c + "_motivo", c + "_pasa", c + "_falla", c + "_nd", c + "_na")]
    with open(out / "capturas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cap_cols)
        w.writeheader(); w.writerows(captures)

    resumen = {"fuente": source, "split": args.split, "umbral_conf": thr,
               "configuracion": {"REF_H": REF_H, "LARGE_TEXT_PX": LARGE_TEXT_PX,
                                 "CUT_1_4_3": CUT_1_4_3, "CUT_1_4_6": CUT_1_4_6,
                                 "CUT_NONTEXT": CUT_NONTEXT, "LINE_HEIGHT_MIN": LINE_HEIGHT_MIN,
                                 "LETTER_SPACING_MIN": LETTER_SPACING_MIN, "WORD_SPACING_MIN": WORD_SPACING_MIN,
                                 "MAX_CHARS_PER_LINE": MAX_CHARS_PER_LINE, "TARGET_MIN": TARGET_MIN,
                                 "TARGET_ENH": TARGET_ENH, "NONTEXT_PAD": NONTEXT_PAD,
                                 "FONT_SIZE_FACTOR": FONT_SIZE_FACTOR, "CAP_H": CAP_H, "X_H": X_H, "DESC_H": DESC_H,
                                 "OCR_MIN_CONF": OCR_MIN_CONF,
                                 "CONTAINER_MIN_COVER": CONTAINER_MIN_COVER},
               "criterios": {}}
    print("\nCriterio   pasa  falla   NA   ND   (capturas)")
    for c in CRITERIA:
        vals = [cp[c] for cp in captures]
        d = {"pasa": vals.count(PASS), "falla": vals.count(FAIL), "NA": vals.count(NA), "ND": vals.count(ND)}
        con = d["pasa"] + d["falla"]
        resumen["criterios"][c] = {**d, "capturas_con_resultado": con,
                                   "cobertura": con / (con + d["ND"]) if con + d["ND"] else 0.0}
        print(f"{c:<9} {d['pasa']:>5} {d['falla']:>6} {d['NA']:>4} {d['ND']:>4}")
    with open(out / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"\nResultados en {out}/ (elementos.csv, capturas.csv, por_imagen.csv, omitidas.csv, resumen.json)")


if __name__ == "__main__":
    main()
