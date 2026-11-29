"""Prepara los datos de entrada para sherlock.sh8.

Sherlock (JavaScript embebido) no puede leer annotations.csv (cajas en sintaxis Python)
ni abrir rutas con caracteres no ASCII de forma fiable, asi que se exporta a una carpeta
con ruta ASCII (por defecto C:/sherlock_oil):

    <out>/manifest.txt        id de las imagenes de validacion (split.json, 20 imagenes)
    <out>/images/<id>.bmp     imagen en escala de grises 8 bit (BGR2GRAY, como en Python)
    <out>/gt/<id>.txt         una caja por linea: "x1 y1 x2 y2"

Uso:  python proyecto_sherlock/export_data.py [--out C:/sherlock_oil] [--split val|train]
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="C:/sherlock_oil")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0,
                    help="solo las N primeras (el grid search de Python usa las 12 primeras de train)")
    ap.add_argument("--color", action="store_true",
                    help="ademas de gris, exporta BMP en color a images_color/ (para AI_detection)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if args.color:
        (out / "images_color").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)

    boxes_by_image = dataset.load_annotations()
    ids = dataset.get_split()[args.split]
    if args.limit > 0:
        ids = ids[:args.limit]

    for image_id in ids:
        image = dataset.read_image(dataset.image_path(image_id))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ok, enc = cv2.imencode(".bmp", gray)
        if not ok:
            raise IOError(f"no se pudo codificar {image_id}")
        enc.tofile(str(out / "images" / f"{image_id}.bmp"))
        if args.color:
            ok, enc_c = cv2.imencode(".bmp", image)
            if not ok:
                raise IOError(f"no se pudo codificar {image_id} (color)")
            enc_c.tofile(str(out / "images_color" / f"{image_id}.bmp"))

        with open(out / "gt" / f"{image_id}.txt", "w") as f:
            for x1, y1, x2, y2 in boxes_by_image.get(image_id, []):
                f.write(f"{x1} {y1} {x2} {y2}\n")

    with open(out / "manifest.txt", "w") as f:
        f.write("\n".join(ids) + "\n")

    print(f"{len(ids)} imagenes ({args.split}) exportadas a {out}")


if __name__ == "__main__":
    main()
