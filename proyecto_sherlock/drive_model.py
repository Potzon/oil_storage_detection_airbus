"""Comparte el modelo de Astrocyte (oil_detect_v1.mod, 76 MB) a traves de Google Drive.

El .mod no va en git; solo `model_info.json` (tamano, sha256 y enlace de Drive).

Quien lo publica (una vez):
  1. Subir C:/astrocyte_oil/models/oil_detect_v1.mod a Drive (navegador) y compartirlo
     ("cualquiera con el enlace: lector", o solo con los companeros).
  2. py -3.12 proyecto_sherlock/drive_model.py publish --url "<enlace de Drive>"
     (calcula el sha256 del .mod local y lo guarda con el enlace en model_info.json; commitear ese json)

Quien lo descarga (otro PC):
  py -3.12 proyecto_sherlock/drive_model.py download     # descarga con gdown y verifica el sha256
  py -3.12 proyecto_sherlock/drive_model.py verify       # solo comprueba un .mod ya descargado a mano

Enlace fuera del repo: `publish --no-link` y quien descarga define OIL_MODEL_URL (o usa --url).
Si el enlace no es publico (solo companeros), descargarlo a mano desde el navegador, dejarlo en
C:/astrocyte_oil/models/ y ejecutar `verify`.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFO = HERE / "model_info.json"
DEFAULT_MOD = "C:/astrocyte_oil/models/oil_detect_v1.mod"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def drive_id(url):
    """Extrae el id de un enlace de Drive (/file/d/<id>/..., ?id=<id>) o acepta el id suelto."""
    m = re.search(r"/d/([\w-]{10,})", url) or re.search(r"[?&]id=([\w-]{10,})", url)
    if m:
        return m.group(1)
    if re.fullmatch(r"[\w-]{10,}", url):
        return url
    sys.exit("No reconozco el enlace de Drive: " + url)


def load_info():
    if not INFO.exists():
        sys.exit(f"Falta {INFO.name}: quien publica el modelo debe ejecutar `publish --url <enlace>`")
    return json.loads(INFO.read_text(encoding="utf-8"))


def cmd_publish(args):
    mod = Path(args.mod)
    if not mod.exists():
        sys.exit(f"No existe {mod}")
    if not args.no_link and not args.url:
        sys.exit("Falta --url (o usa --no-link para no guardar el enlace en el repo)")
    info = {
        "file": mod.name,
        "size_bytes": os.path.getsize(mod),
        "sha256": sha256(mod),
        "model": "YOLOX-S (Astrocyte 1.53), clase oil_tank, tiles 640x640, confianza 0.25, NMS 0.5, max 300",
        "dataset_license": "Airbus Oil Storage Detection, CC BY-NC-SA 4.0 (solo uso no comercial)",
    }
    if not args.no_link:
        info["drive_file_id"] = drive_id(args.url)
        info["drive_url"] = args.url
    INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\nGuardado en {INFO}. Commitea ese fichero (no el .mod).")


def check(mod, info):
    if not mod.exists():
        sys.exit(f"No existe {mod}")
    if sha256(mod) != info["sha256"]:
        sys.exit(f"ERROR: el sha256 de {mod} no coincide con model_info.json (fichero corrupto o version distinta)")
    print(f"OK: {mod}  ({mod.stat().st_size / 1e6:.1f} MB, sha256 verificado)")
    print("Los programas de Sherlock usan C:/astrocyte_oil/models/oil_detect_v1.mod; si lo has dejado en otra "
          "ruta, regenera con:\n  py -3.12 proyecto_sherlock/build_ai_sh8.py --model", str(mod).replace("\\", "/"))


def cmd_verify(args):
    check(Path(args.mod), load_info())


def cmd_download(args):
    info = load_info()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / info["file"]
    link = args.url or os.environ.get("OIL_MODEL_URL") or info.get("drive_file_id")
    if not link:
        sys.exit("No hay enlace: pasa --url o define la variable de entorno OIL_MODEL_URL")
    fid = drive_id(link)
    try:
        import gdown
        print("Descargando con gdown ...")
        if not gdown.download(id=fid, output=str(dest), quiet=False):
            sys.exit("gdown no pudo descargar el fichero (¿el enlace es publico?). Descargalo a mano y usa `verify`.")
    except ImportError:
        print("gdown no instalado (py -3.12 -m pip install gdown); intento descarga directa ...")
        url = f"https://drive.google.com/uc?export=download&id={fid}"
        with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
            if "text/html" in r.headers.get("Content-Type", ""):
                sys.exit("Drive devolvio una pagina HTML (enlace no publico o aviso de virus). Instala gdown "
                         "o descargalo a mano y usa `verify`.")
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    check(dest, info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("publish", help="registra el enlace de Drive + sha256 en model_info.json")
    pb.add_argument("--url", help="enlace de Drive del .mod ya subido")
    pb.add_argument("--no-link", action="store_true",
                    help="no guarda el enlace en model_info.json (se pasa por OIL_MODEL_URL o --url al descargar)")
    pb.add_argument("--mod", default=DEFAULT_MOD)
    pb.set_defaults(func=cmd_publish)

    dn = sub.add_parser("download", help="descarga el .mod desde Drive y verifica el sha256")
    dn.add_argument("--out", default=os.path.dirname(DEFAULT_MOD))
    dn.add_argument("--url", help="enlace de Drive (si no, variable OIL_MODEL_URL o el de model_info.json)")
    dn.set_defaults(func=cmd_download)

    vf = sub.add_parser("verify", help="comprueba el sha256 de un .mod local")
    vf.add_argument("--mod", default=DEFAULT_MOD)
    vf.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
