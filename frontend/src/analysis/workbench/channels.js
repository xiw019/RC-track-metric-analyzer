import { clamp, sec } from "./measurements.js";
import { num, sg } from "../../format.ts";

export function createChannels(desk) {
  const { state } = desk;
  const sampleChannel = { 4: "speed", 5: "accel", 6: "g_long", 7: "g_lat" };
  function channelAt(i, x, k) {
    if (k === 0) return desk.elapsed(i, x) - desk.elapsed(1, x);
    const sample = desk.currentSample(state.selection[i].car, desk.loc(i, x));
    if (!sample) return null;
    // The video label shows the same sample, so one instant has one speed.
    const value = sample[sampleChannel[k]] ?? null;
    return k === 4 ? desk.speed(value) : value;
  }
  function chart(id, keys) {
    let el = desk.$(id),
      [ctx, w, h] = desk.setup(el),
      x = (n) => 84 + ((w - 119) * n) / 200,
      y0 = 33,
      y1 = h - 27,
      dh = (y1 - y0) / keys.length;
    el.xq = (u) => clamp(((u - 84) / (w - 119)) * 200);
    if (!el.width || !el.height) return;
    const seg = sec(state.q) - 1;
    const markers = desk.background(el, ctx, [state.unit, state.selection, seg, ...keys], (pen) =>
      drawChannels(pen, keys, x, y0, y1, dh, seg),
    );
    for (const { i, k, Y, col } of markers) {
      const v = channelAt(i, state.q, k);
      if (Number.isFinite(v))
        desk.dot(ctx, x(state.q), Y(v), 4.6, col, i === 1);
    }
    desk.line(
      ctx,
      [
        [x(state.q), 25],
        [x(state.q), y1],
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
      let v =
          state.selection.length > 1
            ? desk.selectedLap(0).sec[j] - desk.selectedLap(1).sec[j]
            : 0,
        xx = x((j * 200) / 3);
      desk.line(
        ctx,
        [
          [xx, 0],
          [xx, y1],
        ],
        "#676767",
      );
      desk.text(
        ctx,
        "S" +
          (j + 1) +
          (state.selection.length > 1 ? "      " + sg(v) + " s" : ""),
        x(((j + 0.5) * 200) / 3),
        15,
        desk.tone(v),
        13,
        "center",
      );
    }
    for (let j = 0; j <= 10; j++) {
      let u = x(j * 20);
      desk.line(
        ctx,
        [
          [u, y0],
          [u, y1],
        ],
        "#323232",
      );
      desk.text(
        ctx,
        num((j * state.data.length) / 10, 1) + (j === 10 ? " m" : ""),
        u,
        y1 + 13,
        "#aaa",
        11,
        j === 10 ? "right" : "center",
      );
    }
    const names = { 4: "Speed", 5: "Accel", 6: "Long G", 7: "Lat G", 0: "Gap" },
      units = { 4: state.unit, 5: "m/s²", 6: "g", 7: "g", 0: "s" };
    keys.forEach((k, j) => {
      let top = y0 + j * dh + 7,
        bot = top + dh - 15,
        arr = state.selection.map((_, i) =>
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
      desk.text(ctx, names[k], 9, top + 6, desk.W, 12);
      desk.text(ctx, units[k], 9, top + 22, "#aaa", 11);
      for (let v of [hi, (hi + lo) / 2, lo]) {
        desk.line(
          ctx,
          [
            [84, Y(v)],
            [x(200), Y(v)],
          ],
          v ? "#353535" : "#666",
          1,
          v ? [] : [5, 5],
        );
        desk.text(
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
        const colored = k || state.selection.length > 2;
        let col = colored ? desk.co(i) : desk.W;
        for (let n = 1; n <= 200; n++)
          if (Number.isFinite(z[n]) && Number.isFinite(z[n - 1])) {
            if (!colored) {
              ctx.fillStyle = desk.tone(z[n]) + "26";
              ctx.fillRect(x(n - 1), Y(0), x(1) - 84 + 0.5, Y(z[n]) - Y(0));
            }
            desk.line(
              ctx,
              [
                [x(n - 1), Y(z[n - 1])],
                [x(n), Y(z[n])],
              ],
              colored ? col : desk.tone(z[n]),
              1.75,
            );
          }
        // Triangles on the speed curve show where each lap starts to brake.
        if (k === 4)
          for (const { start } of desk.selectedLap(i).braking) {
            const n = clamp((start / state.data.length) * 200), v = z[Math.round(n)];
            if (!Number.isFinite(v)) continue;
            const u = x(n), tip = Y(v) - 4;
            ctx.beginPath();
            ctx.moveTo(u, tip);
            ctx.lineTo(u - 5, tip - 9);
            ctx.lineTo(u + 5, tip - 9);
            ctx.closePath();
            ctx.fillStyle = col;
            ctx.fill();
          }
        markers.push({ i, k, Y, col });
      });
    });
    return markers;
  }

  return { channelAt, chart };
}
