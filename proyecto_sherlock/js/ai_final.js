// ===== ai_final.js: agrega metricas y escribe sherlock_ai_results.json =====
// El tiempo de la 1a imagen incluye la carga del modelo (~5 s); se informa aparte la media sin ella.
(function () {
  var lines = readLines(F_IMGRES);
  var s = { tp: 0, fp: 0, fn: 0, iou: 0, time: 0, timeNoLoad: 0 }, n = lines.length;
  for (var i = 0; i < n; i++) {
    var p = lines[i].split(" ");
    s.tp += parseInt(p[2], 10); s.fp += parseInt(p[3], 10); s.fn += parseInt(p[4], 10);
    s.iou += parseFloat(p[5]); s.time += parseFloat(p[6]);
    if (i > 0) s.timeNoLoad += parseFloat(p[6]);
  }
  var pr = (s.tp + s.fp) > 0 ? s.tp / (s.tp + s.fp) : 0, rc = (s.tp + s.fn) > 0 ? s.tp / (s.tp + s.fn) : 0;
  var f1 = (pr + rc) > 0 ? 2 * pr * rc / (pr + rc) : 0, mi = s.tp > 0 ? s.iou / s.tp : 0;
  var mt = n > 0 ? s.time / n : 0, mt2 = n > 1 ? s.timeNoLoad / (n - 1) : mt;
  var json = '{\n  "yolox_s_astrocyte": {"precision": ' + num6(pr) + ', "recall": ' + num6(rc) + ', "f1": ' + num6(f1) +
    ', "mean_iou_matched": ' + num6(mi) + ', "tp": ' + s.tp + ', "fp": ' + s.fp + ', "fn": ' + s.fn +
    ', "mean_inference_time_s": ' + num6(mt) + ', "mean_inference_time_s_without_model_load": ' + num6(mt2) +
    ', "images": ' + n + '}\n}\n';
  writeText(DATA_DIR + "\\sherlock_ai_results.json", json);
  log("== yolox_s_astrocyte P=" + num6(pr) + " R=" + num6(rc) + " F1=" + num6(f1) + " IoU=" + num6(mi) +
      " t/img=" + num6(mt) + " s (sin carga del modelo: " + num6(mt2) + " s)");
  log("Resultados en " + DATA_DIR + "\\sherlock_ai_results.json");
})();
