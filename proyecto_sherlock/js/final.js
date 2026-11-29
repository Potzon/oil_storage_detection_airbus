// ===== final.js: agrega las metricas por imagen y escribe sherlock_results.json =====
(function () {
  var lines = readLines(F_IMGRES), g, m, i;
  var acc = [];                                    // acc[g] = {blob, dens, n} para la configuracion g
  for (g = 0; g < CFGS.length; g++)
    acc.push({ blob: { tp: 0, fp: 0, fn: 0, iou: 0, time: 0 }, dens: { tp: 0, fp: 0, fn: 0, iou: 0, time: 0 }, n: 0 });

  for (i = 0; i < lines.length; i++) {
    var p = lines[i].split(" "), a = acc[parseInt(p[0], 10)];
    var tImg = parseFloat(p[12]), tPost = parseFloat(p[13]);
    a.blob.tp += parseInt(p[3], 10); a.blob.fp += parseInt(p[4], 10); a.blob.fn += parseInt(p[5], 10);
    a.blob.iou += parseFloat(p[6]); a.blob.time += tImg;
    a.dens.tp += parseInt(p[8], 10); a.dens.fp += parseInt(p[9], 10); a.dens.fn += parseInt(p[10], 10);
    a.dens.iou += parseFloat(p[11]); a.dens.time += tImg + tPost;
    a.n++;
  }

  function metrics(s, n) {
    var pr = (s.tp + s.fp) > 0 ? s.tp / (s.tp + s.fp) : 0;
    var rc = (s.tp + s.fn) > 0 ? s.tp / (s.tp + s.fn) : 0;
    return { p: pr, r: rc, f1: (pr + rc) > 0 ? 2 * pr * rc / (pr + rc) : 0,
             iou: s.tp > 0 ? s.iou / s.tp : 0, t: n > 0 ? s.time / n : 0 };
  }

  var parts = [], best = { blob: [-1, ""], dens: [-1, ""] };
  var kinds = [["blob", "blob"], ["dens", "blob_density"]];
  for (g = 0; g < CFGS.length; g++) {
    for (m = 0; m < 2; m++) {
      var s = acc[g][kinds[m][0]], x = metrics(s, acc[g].n), name = kinds[m][1] + "_" + cfgName(g);
      parts.push('  "' + name + '": {"form_factor_min": ' + CFGS[g].ff + ', "area_min": ' + CFGS[g].area +
        ', "precision": ' + num6(x.p) + ', "recall": ' + num6(x.r) + ', "f1": ' + num6(x.f1) +
        ', "mean_iou_matched": ' + num6(x.iou) + ', "tp": ' + s.tp + ', "fp": ' + s.fp + ', "fn": ' + s.fn +
        ', "mean_inference_time_s": ' + num6(x.t) + ', "images": ' + acc[g].n + '}');
      log("== " + name + " P=" + num6(x.p) + " R=" + num6(x.r) + " F1=" + num6(x.f1) +
          " IoU=" + num6(x.iou) + " t/img=" + num6(x.t) + " s");
      if (x.f1 > best[kinds[m][0]][0]) best[kinds[m][0]] = [x.f1, cfgName(g)];
    }
  }
  if (CFGS.length > 1)
    log("MEJOR sobre estas imagenes: blob " + best.blob[1] + " (F1 " + num6(best.blob[0]) +
        "), blob_density " + best.dens[1] + " (F1 " + num6(best.dens[0]) + ")");
  writeText(F_RESULTS, "{\n" + parts.join(",\n") + "\n}\n");
  log("Resultados en " + F_RESULTS);
})();
