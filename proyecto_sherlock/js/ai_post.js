// ===== ai_post.js: lee las detecciones del tile; en el ultimo tile fusiona (NMS) y evalua =====
// Salidas de AI_detection: num_objects, center (puntos), width, height, angle, centroid.
// center/width/height son LOCALES al tile (verificado): caja global = center -/+ size/2 + origen del tile.
(function () {
  var AI_NMS_IOU = 0.4;                            // igual que detect_full_image de YOLOv8 (iou_nms=0.4)
  var AI_MAX_DET = 300;
  var k = ve.iter.value;
  var i = Math.floor(k / N_TILES), t = k % N_TILES;
  var tx = XS[t % XS.length], ty = XS[Math.floor(t / XS.length)];

  if (k === 0) {                                   // comprobacion en la primera iteracion
    var w0 = ve.workspace_color32A.image.width, h0 = ve.workspace_color32A.image.height;
    log("primera iteracion: workspace " + w0 + "x" + h0);
    if (w0 !== IMG_SIZE || h0 !== IMG_SIZE)
      throw new Error("El workspace no tiene " + IMG_SIZE + "x" + IMG_SIZE + " (" + w0 + "x" + h0 + ")");
  }

  var d = ve.AI_detectionA, n = d.num_objects;
  var cen = d.center, wid = d.width, hei = d.height;
  var bl = [], j;
  for (j = 0; j < n && j < AI_MAX_DET; j++) {
    var cx = px(cen[j]) + tx, cy = py(cen[j]) + ty, hw = wid[j] / 2, hh = hei[j] / 2;
    bl.push((cx - hw) + " " + (cy - hh) + " " + (cx + hw) + " " + (cy + hh));
  }
  if (bl.length > 0) appendText(fBoxes(0), bl.join("\n") + "\n");

  if (t === N_TILES - 1) {                         // ultimo tile de la imagen: NMS entre tiles + evaluacion
    var ids = manifestIds();
    var gt = readBoxes(DATA_DIR + "\\gt\\" + ids[i] + ".txt");
    var tImg = (now() - ve.t_img.value) / 1000;
    var kept = nms(readBoxes(fBoxes(0)), AI_NMS_IOU);
    var m = matchDetections(kept, gt);
    appendText(F_IMGRES, [ids[i], kept.length, m.tp, m.fp, m.fn, num6(m.sumIou), num6(tImg)].join(" ") + "\n");
    writeText(fBoxes(0), "");
    log("[" + (i + 1) + "/" + ids.length + "] " + ids[i].substr(0, 8) + " gt=" + gt.length +
        " pred=" + kept.length + " tp=" + m.tp + " | " + num6(tImg) + " s");
  }

  ve.iter.value = k + 1;
})();
