"""Evalua las detecciones que sherlock_ai.sh8 guarda en <out-dir>/detections_ai/<id>.txt.

Sherlock ejecuta la deteccion (AI_detection + tiles); aqui se hace el NMS entre tiles y se calculan
P/R/F1 e IoU con el mismo codigo que el proyecto Python (src/evaluate.py: IoU >= 0.5, matching greedy).
AI_detection no da confianza por caja: el NMS y el matching van en orden de llegada (se pasan
scores decrecientes para que el desempate sea ese orden y no el de numpy).

Uso:  py -3.12 proyecto_sherlock/evaluate_sherlock_ai.py [--data-dir datos_val] [--out-dir C:/sherlock_oil] [--nms-iou 0.4]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.evaluate import aggregate_metrics, match_detections, non_max_suppression  # noqa: E402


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
