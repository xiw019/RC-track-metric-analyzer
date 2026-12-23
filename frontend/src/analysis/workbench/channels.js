const sampleChannel = { 5: "accel", 6: "g_long", 7: "g_lat" };
function channelAt(i, x, k) {
  if (k === 0) return elapsed(i, x) - elapsed(1, x);
  const sample = curr(selection[i].car, loc(i, x));
  if (!sample) return null;
  return k === 4
    ? speed(settings.alignment.interpolate(race(i).speed, x))
    : sample[sampleChannel[k]] ?? null;
}
function chart(id, keys) {
  let el = $(id),
    [ctx, w, h] = setup(el),
    x = (n) => 84 + ((w - 119) * n) / 200,
    y0 = 33,
    y1 = h - 27,
    dh = (y1 - y0) / keys.length;
  el.xq = (u) => clamp(((u - 84) / (w - 119)) * 200);
  if (!el.width || !el.height) return;
  const seg = sec(q) - 1;
  const key = [
    w,
    h,
    el.width,
    el.height,
    devicePixelRatio,
    document.documentElement.lang,
    page,
    unit,
    ...selection.map((item) => item.car + "," + item.lap),
    seg,
    ...keys,
  ].join("|");
  if (el.background?.key !== key) {
    const layer = document.createElement("canvas");
    layer.width = el.width;
    layer.height = el.height;
    const pen = layer.getContext("2d");
    pen.setTransform(ctx.getTransform());
    const markers = drawChannels(pen, keys, x, y0, y1, dh, seg);
    el.background = { key, layer, markers };
  }
  ctx.save();
  ctx.resetTransform();
  ctx.drawImage(el.background.layer, 0, 0);
  ctx.restore();
  for (const { i, k, Y, col } of el.background.markers) {
    const v = channelAt(i, q, k);
    if (Number.isFinite(v)) dot(ctx, x(q), Y(v), 4.6, col, i === 1);
  }
  line(
    ctx,
    [
      [x(q), 25],
      [x(q), y1],
    ],
    "#ddd",
    1,
  );
}

// The canvas belongs to one recording. Only the cursor and dots move within a sector.
function drawChannels(ctx, keys, x, y0, y1, dh, seg) {
  const markers = [];
  ctx.fillStyle = "#1c1c1c";
  ctx.fillRect(x((seg * 200) / 3), 0, x(200 / 3) - 84, y1);
  for (let j = 0; j < 3; j++) {
    let v = selection.length > 1 ? race(0).sec[j] - race(1).sec[j] : 0,
      xx = x((j * 200) / 3);
    line(
      ctx,
      [
        [xx, 0],
        [xx, y1],
      ],
      "#676767",
    );
    text(
      ctx,
      "S" + (j + 1) + (selection.length > 1 ? "      " + sg(v) + " s" : ""),
      x(((j + 0.5) * 200) / 3),
      15,
      tone(v),
      13,
      "center",
    );
  }
  for (let j = 0; j <= 10; j++) {
    let u = x(j * 20);
    line(
      ctx,
      [
        [u, y0],
        [u, y1],
      ],
      "#323232",
    );
    text(
      ctx,
      num((j * d.length) / 10, 1) + (j === 10 ? " m" : ""),
      u,
      y1 + 13,
      "#aaa",
      11,
      j === 10 ? "right" : "center",
    );
  }
  const names = { 4: "Speed", 5: "Accel", 6: "Long G", 7: "Lat G", 0: "Gap" },
    units = { 4: unit, 5: "m/s²", 6: "g", 7: "g", 0: "s" };
  keys.forEach((k, j) => {
    let top = y0 + j * dh + 7,
      bot = top + dh - 15,
      arr = selection.map((_, i) =>
        Array.from({ length: 201 }, (_, n) => channelAt(i, n, k)),
      );
    let peak = Math.max(
        0.1,
        ...arr.flat().filter(Number.isFinite).map(Math.abs),
      ),
      step = k === 4 ? 10 : k === 5 ? 5 : k ? 0.5 : 0.1,
      hi = Math.ceil(peak / step) * step,
      lo = k === 4 ? 0 : -hi,
      Y = (v) => bot - ((v - lo) / (hi - lo)) * (bot - top);
    text(ctx, names[k], 9, top + 6, W, 12);
    text(ctx, units[k], 9, top + 22, "#aaa", 11);
    for (let v of [hi, (hi + lo) / 2, lo]) {
      line(
        ctx,
        [
          [84, Y(v)],
          [x(200), Y(v)],
        ],
        v ? "#353535" : "#666",
        1,
        v ? [] : [5, 5],
      );
      text(
        ctx,
        num(v, Number.isInteger(v) ? 0 : 1),
        77,
        Y(v),
        "#bdbdbd",
        11,
        "right",
      );
    }
    arr.forEach((z, i) => {
      if (!k && i === 1) return;
      const colored = k || selection.length > 2;
      let col = colored ? co(i) : W;
      for (let n = 1; n <= 200; n++)
        if (Number.isFinite(z[n]) && Number.isFinite(z[n - 1])) {
          if (!colored) {
            ctx.fillStyle = tone(z[n]) + "26";
            ctx.fillRect(x(n - 1), Y(0), x(1) - 84 + 0.5, Y(z[n]) - Y(0));
          }
          line(
            ctx,
            [
              [x(n - 1), Y(z[n - 1])],
              [x(n), Y(z[n])],
            ],
            colored ? col : tone(z[n]),
            1.75,
          );
        }
      markers.push({ i, k, Y, col });
    });
  });
  return markers;
}
