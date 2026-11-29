// ===== post.js: recoge los blobs de la iteracion; al cerrar tile/imagen agrupa, filtra y evalua =====
// Los centroides de connectivity_binary vienen en coordenadas de la IMAGEN (verificado en Sherlock).
(function () {
  var k = ve.iter.value;
  var i = Math.floor(k / PER_IMAGE), r = k % PER_IMAGE;
  var h = r % N_THR, g, q;

  if (k === 0) {                                   // comprobacion en la primera iteracion
    var w = ve.workspace_mono8A.image.width, hh = ve.workspace_mono8A.image.height;
    log("primera iteracion: workspace " + w + "x" + hh);
    if (w !== IMG_SIZE || hh !== IMG_SIZE)
      throw new Error("El workspace no tiene " + IMG_SIZE + "x" + IMG_SIZE + " (" + w + "x" + hh + ")");
  }

  // ---- 1. blobs de este umbral -> candidatos del tile "x y radio form_factor"
  var cc = ve.connectivity_binaryA, n = cc.count;
  if (n > 0) {
    var ff = cc.form_factor, area = cc.area, cen = cc.centroid, out = [];
    for (var j = 0; j < n; j++) {
      if (ff[j] < FF_MIN) continue;
      out.push(num6(px(cen[j])) + " " + num6(py(cen[j])) + " " + num6(Math.sqrt(area[j] / Math.PI)) +
               " " + num6(ff[j]));
    }
    if (out.length > 0) appendText(F_CANDS, out.join("\n") + "\n");
  }

  // ---- 2. ultimo umbral del tile: agrupar entre umbrales, una vez por cada minimo de form_factor
  if (h === N_THR - 1) {
    var lines = readLines(F_CANDS), cands = [];
    for (q = 0; q < lines.length; q++) {
      var p = lines[q].split(" ");
      cands.push({ x: parseFloat(p[0]), y: parseFloat(p[1]), r: parseFloat(p[2]), ff: parseFloat(p[3]) });
    }
    for (g = 0; g < CFGS.length; g++) {
      var sub = [];
      for (q = 0; q < cands.length; q++)
        if (cands[q].ff >= CFGS[g].ff && Math.PI * cands[q].r * cands[q].r >= CFGS[g].area - 0.01) sub.push(cands[q]);
      var cl = clusterBlobs(sub), bl = [];
      for (q = 0; q < cl.length; q++)
        bl.push((cl[q].x - cl[q].r) + " " + (cl[q].y - cl[q].r) + " " +
                (cl[q].x + cl[q].r) + " " + (cl[q].y + cl[q].r));
      if (bl.length > 0) appendText(fBoxes(g), bl.join("\n") + "\n");
    }
    writeText(F_CANDS, "");
  }

  // ---- 3. ultima iteracion de la imagen: NMS, densidad y evaluacion por cada minimo de form_factor
  if (r === PER_IMAGE - 1) {
    var ids = manifestIds();
    var gt = readBoxes(DATA_DIR + "\\gt\\" + ids[i] + ".txt");
    var tImg = (now() - ve.t_img.value) / 1000;
    for (g = 0; g < CFGS.length; g++) {
      var t1 = now();
      var blob = nms(readBoxes(fBoxes(g)), NMS_IOU);
      var dens = filterByDensity(blob, DENSITY.radius, DENSITY.minNeighbors);
      var tPost = (now() - t1) / 1000;
      var m1 = matchDetections(blob, gt), m2 = matchDetections(dens, gt);
      appendText(F_IMGRES, [g, ids[i], blob.length, m1.tp, m1.fp, m1.fn, num6(m1.sumIou),
                            dens.length, m2.tp, m2.fp, m2.fn, num6(m2.sumIou),
                            num6(tImg), num6(tPost)].join(" ") + "\n");
      writeText(fBoxes(g), "");
      if (CFGS.length <= 3)
        log("[" + (i + 1) + "/" + ids.length + "] " + ids[i].substr(0, 8) + " " + cfgName(g) +
            " gt=" + gt.length + " blob: pred=" + blob.length + " tp=" + m1.tp +
            " | densidad: pred=" + dens.length + " tp=" + m2.tp);
    }
    if (CFGS.length > 3) log("[" + (i + 1) + "/" + ids.length + "] " + ids[i].substr(0, 8) + " gt=" + gt.length +
                             " evaluadas " + CFGS.length + " configuraciones");
  }

  ve.iter.value = k + 1;
})();
