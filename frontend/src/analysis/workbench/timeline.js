import { num } from "../../format.ts";

export function createTimeline(desk) {
  const { state } = desk;
  function paintTimeline() {
    desk.put(
      "where",
      desk.frameTime(state.frame) + " / " + num(state.data.duration) + " s",
    );
    desk.$("slider").value = state.frame;
    if (!state.data.cars.length) return;
    if (state.page === 2)
      state.data.cars.forEach((_, i) => {
        desk.put("rfocus" + i, num(desk.speed(desk.currentSample(i)?.speed), 1) + " " + state.unit);
      });
    if (desk.$("bird")) desk.overhead("bird");
    const chart = desk.$("chart");
    if (!chart) return;
    const [ctx, w, h] = desk.setup(chart);
    if (!chart.width || !chart.height) return;
    const frameX = desk.background(chart, ctx, [state.activeCar, state.unit], (pen) =>
      drawTimeline(chart, pen, w, h),
    );
    const x = frameX(state.frame);
    desk.line(
      ctx,
      [
        [x, 6],
        [x, h - 22],
      ],
      desk.W,
      1.4,
    );
  }
  function drawTimeline(chart, ctx, w, h) {
    const span = Math.max(1, state.data.last - state.data.first),
      x = (f) => 45 + ((w - 70) * (f - state.data.first)) / span,
      y = (v) => h - 22 - ((h - 39) * v) / state.data.ceiling;
    chart.xq = (u) => state.data.first + ((u - 45) * span) / (w - 70);
    for (let n = 0; n <= 3; n++) {
      const v = (n * state.data.ceiling) / 3;
      desk.text(ctx, num(desk.speed(v), 1), 36, y(v), "#bbb", 11, "right");
      desk.line(
        ctx,
        [
          [45, y(v)],
          [w - 25, y(v)],
        ],
        "#333",
      );
    }
    for (let i = 0; i <= 8; i++) {
      let f = state.data.first + (i * span) / 8;
      desk.text(
        ctx,
        num(f / state.data.fps, 1) + " s",
        x(f),
        h - 10,
        "#bbb",
        11,
        "center",
      );
    }
    for (let i = 0; i < state.data.cars.length; i++) {
      ctx.strokeStyle = desk.cols[i];
      ctx.lineWidth = i === state.activeCar ? 2 : 1;
      ctx.globalAlpha = i === state.activeCar ? 1 : 0.55;
      let previous = -2;
      ctx.beginPath();
      for (const { frame, speed } of desk
        .carAt(i)
        .samples.range(state.data.first, state.data.last + 1)) {
        if (!Number.isFinite(speed)) continue;
        ctx[frame === previous + 1 ? "lineTo" : "moveTo"](x(frame), y(speed));
        previous = frame;
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    return x;
  }

  return { paintTimeline, drawTimeline };
}
