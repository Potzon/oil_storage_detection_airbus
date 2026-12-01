"""Evalua las detecciones que sherlock_ai_evaluate.sh8 guarda en <out-dir>/detections_ai/<id>.txt.

Sherlock ejecuta la deteccion (AI_detection + tiles); aqui se hace el NMS entre tiles y se calculan
P/R/F1 e IoU con el mismo codigo que el proyecto Python (copia de src/evaluate.py: IoU >= 0.5, matching greedy).
AI_detection no da confianza por caja: el NMS y el matching van en orden de llegada (se pasan
scores decrecientes para que el desempate sea ese orden y no el de numpy).

Uso:  py -3.12 proyecto_sherlock/evaluate_sherlock_ai.py [--data-dir datos_val] [--out-dir C:/sherlock_oil] [--nms-iou 0.4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# ---- iou, match_detections, aggregate_metrics y non_max_suppression: copia de src/evaluate.py del proyecto
# ---- Python (para que esta carpeta se pueda entregar y ejecutar sola) ----
def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


def match_detections(pred_boxes, gt_boxes, iou_threshold=0.5, scores=None):
    """Empareja predicciones con ground truth de forma greedy.

    Si se pasan `scores`, las predicciones se procesan de mayor a menor
    confianza. Sin scores (p.ej. Hough) se procesan en el orden recibido.

    Devuelve (matched_ious, n_tp, n_fp, n_fn).
    """
    order = range(len(pred_boxes))
    if scores is not None:
        order = sorted(order, key=lambda i: scores[i], reverse=True)

    gt_used = [False] * len(gt_boxes)
    matched_ious = []
    n_tp = 0

    for i in order:
        best_iou = 0.0
        best_j = -1
        for j, gt_box in enumerate(gt_boxes):
            if gt_used[j]:
                continue
            cur_iou = iou(pred_boxes[i], gt_box)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            gt_used[best_j] = True
            matched_ious.append(best_iou)
            n_tp += 1

    n_fp = len(pred_boxes) - n_tp
    n_fn = len(gt_boxes) - n_tp
    return matched_ious, n_tp, n_fp, n_fn


def aggregate_metrics(per_image_results):
    """per_image_results: lista de (matched_ious, n_tp, n_fp, n_fn)."""
    total_tp = sum(r[1] for r in per_image_results)
    total_fp = sum(r[2] for r in per_image_results)
    total_fn = sum(r[3] for r in per_image_results)
    all_ious = [iou_val for r in per_image_results for iou_val in r[0]]

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou = sum(all_ious) / len(all_ious) if all_ious else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_iou_matched": float(mean_iou),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
    }


def non_max_suppression(boxes, scores, iou_threshold=0.4):
    """NMS generico: boxes es una lista de (x1,y1,x2,y2), scores paralelos.

    Si no hay score real (p.ej. detectores clasicos sin confianza), pasar una
    lista de 1.0 del mismo tamano: el orden de desempate sera el de entrada.
    """
    if not boxes:
        return [], []

    boxes_arr = np.array(boxes, dtype=np.float32)
    scores_arr = np.array(scores, dtype=np.float32)

    x1, y1, x2, y2 = boxes_arr[:, 0], boxes_arr[:, 1], boxes_arr[:, 2], boxes_arr[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores_arr.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        union = areas[i] + areas[order[1:]] - inter
        iou_vals = np.where(union > 0, inter / union, 0.0)

        order = order[1:][iou_vals <= iou_threshold]

    kept_boxes = [tuple(float(v) for v in boxes_arr[i]) for i in keep]
    kept_scores = [float(scores_arr[i]) for i in keep]
    return kept_boxes, kept_scores


def read_boxes(path):
    boxes = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 4:
            boxes.append(tuple(float(v) for v in parts))
    return boxes


def read_times(path):
    """[(id, segundos)] en orden cronologico (la primera incluye la carga del modelo)."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                rows.append((parts[0], float(parts[1])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE / "datos_val"), help="manifest.txt y gt/ (imagenes de validacion)")
    ap.add_argument("--out-dir", default="C:/sherlock_oil", help="detections_ai/ y times_ai.txt que escribe Sherlock")
    ap.add_argument("--nms-iou", type=float, default=0.4, help="NMS entre tiles (YOLOv8 en Python: 0.4)")
    ap.add_argument("--iou", type=float, default=0.5, help="umbral de IoU del matching")
    ap.add_argument("--out", default=None, help="JSON de salida (por defecto <out-dir>/sherlock_ai_results.json)")
    args = ap.parse_args()

    data, res = Path(args.data_dir), Path(args.out_dir)
    ids = [l.strip() for l in (data / "manifest.txt").read_text().splitlines() if l.strip()]
    missing = [i for i in ids if not (res / "detections_ai" / f"{i}.txt").exists()]
    if missing:
        sys.exit(f"Faltan detecciones de {len(missing)}/{len(ids)} imagenes (ejecuta el programa en Sherlock "
                 f"una vez por imagen): {', '.join(m[:8] for m in missing)}")

    per_image, n_pred = [], 0
    for image_id in ids:
        raw = read_boxes(res / "detections_ai" / f"{image_id}.txt")
        gt = read_boxes(data / "gt" / f"{image_id}.txt")
        scores = [1.0 - k * 1e-4 for k in range(len(raw))]          # orden de llegada
        kept, _ = non_max_suppression(raw, scores, args.nms_iou)
        per_image.append(match_detections(kept, gt, args.iou))
        n_pred += len(kept)
        _, tp, fp, fn = per_image[-1]
        print(f"{image_id[:8]}  gt={len(gt):4d} pred={len(kept):4d} tp={tp:4d} fp={fp:4d} fn={fn:4d}")

    m = aggregate_metrics(per_image)
    rows_t = read_times(res / "times_ai.txt")
    if len(rows_t) != len(ids):
        print(f"AVISO: times_ai.txt tiene {len(rows_t)} filas (hay {len(ids)} imagenes): mezcla de varias pasadas; "
              f"borralo (preparar_datos.bat) y vuelve a ejecutar las 20 para medir el tiempo")
    last = {}
    for k, (i, s) in enumerate(rows_t):
        last[i] = (k, s)
    rows = sorted((v for i, v in last.items() if i in ids))      # (orden cronologico, segundos)
    times = [s for _, s in rows]
    m["images"] = len(ids)
    if times:
        m["mean_inference_time_s"] = sum(times) / len(times)
        rest = times[1:] or times                                 # la 1a incluye la carga del modelo
        m["mean_inference_time_s_without_model_load"] = sum(rest) / len(rest)

    out = Path(args.out) if args.out else res / "sherlock_ai_results.json"
    out.write_text(json.dumps({"yolox_s_astrocyte": m}, indent=2) + "\n")
    print(f"\nP={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} IoU={m['mean_iou_matched']:.4f} "
          f"tp={m['tp']} fp={m['fp']} fn={m['fn']}")
    if times:
        print(f"tiempo/img = {m['mean_inference_time_s']:.2f} s "
              f"(sin carga del modelo: {m['mean_inference_time_s_without_model_load']:.2f} s)")
    print(f"Guardado en {out}")


if __name__ == "__main__":
    main()
