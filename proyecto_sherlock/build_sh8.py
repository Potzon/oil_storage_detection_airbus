"""Genera sherlock.sh8 incrustando detector.js como instrumento `system:script`.

El .sh8 es un JSON; se parte del propio sherlock.sh8 existente (fuente de imagen fileA,
acquireA y workspace_mono8A) y se anade/reemplaza el instrumento de script `oil_tanks`.

Uso:  python proyecto_sherlock/build_sh8.py [--data-dir C:/sherlock_oil] [--max-images N]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SH8 = HERE / "sherlock.sh8"
JS = HERE / "detector.js"
NAME = "oil_tanks"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="C:/sherlock_oil")
    ap.add_argument("--max-images", type=int, default=0, help="0 = las 20 de validacion")
    args = ap.parse_args()

    code = JS.read_text(encoding="utf-8")
    code = code.replace("@DATA_DIR@", args.data_dir.replace("/", "\\\\"))
    code = code.replace("var MAX_IMAGES = 0;", f"var MAX_IMAGES = {args.max_images};")

    prog = json.loads(SH8.read_text(encoding="utf-8"))
    children = prog["engine"]["program"][0]["data"]["children"]
    children[:] = [c for c in children if c.get("instr") != NAME]
    children.append({
        "data": {
            "code": {"script": code},
            "enabled": {"bool": True},
            "name": NAME,
        },
        "id": "system:script",
        "instr": NAME,
    })

    SH8.write_text(json.dumps(prog, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{SH8} generado ({len(code)} caracteres de JavaScript)")


if __name__ == "__main__":
    main()
