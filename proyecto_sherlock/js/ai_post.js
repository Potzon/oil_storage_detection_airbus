// Guarda en detections_ai\<id>.txt las cajas del tile actual, en coordenadas de la imagen completa.
// AI_detection devuelve center/width/height relativos al tile, asi que se suma la esquina del tile.
// El NMS entre tiles y las metricas (P/R/F1) las calcula evaluate_sherlock_ai.py.
var tile = ve.iter.value;                                     // 0..24
var x0 = ve.rectA.cx - 320, y0 = ve.rectA.cy - 320;           // esquina superior izquierda del tile
var id = ("" + ve.dirA.current_file).replace(/\.[^.]*$/, ""); // nombre de la imagen sin extension
var out = "@OUT_DIR@\\detections_ai\\" + id + ".txt";

var text = "";
var d = ve.AI_detectionA;
for (var i = 0; i < d.num_objects; i++) {
  var c = d.center[i];
  var x = (c.x !== undefined ? c.x : c[0]) + x0, y = (c.y !== undefined ? c.y : c[1]) + y0;
  text += (x - d.width[i] / 2) + " " + (y - d.height[i] / 2) + " " +
          (x + d.width[i] / 2) + " " + (y + d.height[i] / 2) + "\n";
}

var f = vs.File();
var mode = vs.File.OpenMode.WriteOnly | vs.File.OpenMode.Text;
f.open(out, mode | (tile === 0 ? vs.File.OpenMode.Truncate : vs.File.OpenMode.Append));
f.write(text);
f.close();

if (tile === 24) {                                            // ultimo tile: tiempo de la imagen (s)
  f.open("@OUT_DIR@\\times_ai.txt", mode | vs.File.OpenMode.Append);
  f.write(id + " " + ve.timer_elapsedA.elapsed_ms / 1000 + "\n");
  f.close();
}
