"""Convierte los JPG de datos_val/images en BMP de color (datos_val/images_color).

Es opcional: preparar_datos.bat copia estos BMP a C:/sherlock_oil si existen y, si no, copia los JPG
(Sherlock tambien los lee). Los BMP son los que dieron los resultados del README.

Uso:  py -3.12 proyecto_sherlock/export_data.py
"""
from pathlib import Path

import cv2
import numpy as np

DATOS = Path(__file__).resolve().parent / "datos_val"


def main():
    salida = DATOS / "images_color"
    salida.mkdir(exist_ok=True)
    jpgs = sorted((DATOS / "images").glob("*.jpg"))
    for jpg in jpgs:
        imagen = cv2.imdecode(np.fromfile(str(jpg), dtype=np.uint8), cv2.IMREAD_COLOR)
        ok, bmp = cv2.imencode(".bmp", imagen)
        if not ok:
            raise IOError(f"no se pudo codificar {jpg.name}")
        bmp.tofile(str(salida / f"{jpg.stem}.bmp"))
    print(f"{len(jpgs)} imagenes convertidas en {salida}")


if __name__ == "__main__":
    main()
