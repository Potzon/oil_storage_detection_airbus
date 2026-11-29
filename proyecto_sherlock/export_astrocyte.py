"""Exporta los tiles YOLO del proyecto al formato de importacion de Astrocyte (deteccion de objetos).

Astrocyte (modulo Object Detection) crea datasets desde imagenes + ficheros de anotaciones, no
desde YOLO. Se usa "Annotated import > Text file description": un .txt por imagen, separador
TAB, columnas  clase  X1  Y1  X2  Y2  (pixeles, esquina sup-izq y esquina inf-der).

Salida (ruta ASCII, Astrocyte/Cortex no se lleva bien con '5º'):
    <out>/train/images/*.jpg   <out>/train/annotations/*.txt     (783 tiles de las 78 imagenes de train)
    <out>/val/images/*.jpg     <out>/val/annotations/*.txt       (500 tiles de las 20 imagenes de val)

Uso:  py -3.12 proyecto_sherlock/export_astrocyte.py [--out C:/astrocyte_oil]
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset  # noqa: E402

YOLO_DIR = ROOT / "yolo_dataset"
CLASS_NAME = "oil-storage-tank"


def export_split(split, out_dir):
    img_out = out_dir / split / "images"
    ann_out = out_dir / split / "annotations"
    img_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)

    n_img = n_box = 0
    for img_path in sorted((YOLO_DIR / "images" / split).glob("*.jpg")):
        label_path = YOLO_DIR / "labels" / split / f"{img_path.stem}.txt"
        image = dataset.read_image(img_path)
        h, w = image.shape[:2]
        shutil.copyfile(img_path, img_out / img_path.name)

        lines = []
        if label_path.exists():
            for raw in label_path.read_text().splitlines():
                parts = raw.split()
                if len(parts) < 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                x1 = max(0, round((cx - bw / 2) * w))
                y1 = max(0, round((cy - bh / 2) * h))
                x2 = min(w, round((cx + bw / 2) * w))
                y2 = min(h, round((cy + bh / 2) * h))
                if x2 > x1 and y2 > y1:
                    lines.append(f"{CLASS_NAME}\t{x1}\t{y1}\t{x2}\t{y2}")
        (ann_out / f"{img_path.stem}.txt").write_text("\n".join(lines) + "\n", newline="\n")
        n_img += 1
        n_box += len(lines)
    print(f"{split}: {n_img} imagenes ({w}x{h}), {n_box} cajas -> {out_dir / split}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="C:/astrocyte_oil")
    args = ap.parse_args()
    out = Path(args.out)
    for split in ("train", "val"):
        export_split(split, out)


if __name__ == "__main__":
    main()
