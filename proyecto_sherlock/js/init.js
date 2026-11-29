// ===== init.js: se ejecuta una vez antes del bucle =====
(function () {
  writeText(F_RUNLOG, "");
  writeText(F_CANDS, "");
  writeText(F_IMGRES, "");
  for (var g = 0; g < CFGS.length; g++) writeText(fBoxes(g), "");
  var ids = manifestIds();
  if (ids.length === 0) throw new Error("manifest.txt vacio o inexistente en " + DATA_DIR);
  ve.iter.value = 0;
  ve.new_img.value = 0;
  ve.n_iter.value = ids.length * PER_IMAGE;
  ve.t_img.value = 0;
  log("init: " + ids.length + " imagenes, " + N_TILES + " tiles, " + N_THR + " umbrales -> " +
      (ids.length * PER_IMAGE) + " iteraciones; form_factor min [" + FF_GRID.join(", ") + "] x area min [" +
      AREA_GRID.join(", ") + "] = " + CFGS.length + " configuraciones");
})();
