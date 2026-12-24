import {
  btn,
  block,
  head,
  canvas,
  band,
  split,
  tab,
  row,
  add,
} from "./markup.js";
import { clamp, num } from "./measurements.js";

export function createTimeline(desk) {
  const { state, root, env } = desk;
  // Incomplete sessions still have a time axis. Never manufacture distance traces.
  function timelinePage() {
    const tracked = state.data.cars.length > 0;
    const lapsTotal = desk.allLaps().length;
    const reason = !tracked
      ? "Choose the track and cars to start analysis."
      : !state.data.hasCalibration
        ? "Calibrate the track for speed and distance."
        : !state.data.hasFinish
          ? "Set a finish line to time laps."
          : lapsTotal < 2
            ? "Two complete laps are needed for comparison."
            : "Some laps have incomplete distance data. All recorded times are shown.";
    const action = !state.data.hasCalibration
      ? btn("Track setup", ["leave", "scale"], "action")
      : !tracked
        ? btn("Choose cars", ["leave", "select"], "action")
        : !state.data.hasFinish
          ? btn("Place the line", ["leave", "finish"], "action")
          : btn("Review tracking", ["leave", "select"]);
    desk.context("Run report", (tracked ? desk.carSelect() : "") + action);
    const cameraView = block(
      head(
        "Camera",
        num(state.data.duration, 1) +
          " s　 /　 " +
          num(state.data.fps, 1) +
          " fps",
      ) + canvas("cam"),
    );
    const message = add("<span>" + reason + "</span>", "detail");
    const stats = band(
      tracked
        ? [
            ["Speed", "—", state.unit, desk.cols[state.activeCar], "speed"],
            [
              "Peak",
              state.data.hasSpeed
                ? num(
                    desk.speed(desk.carAt(state.activeCar).stats.top_speed),
                    1,
                  )
                : "—",
              state.unit,
            ],
            ["Lap", "—", "", desk.W, "nowLap"],
            ["Best lap", num(desk.raceBest(state.activeCar)?.total), "s"],
            [
              "Observed",
              num(desk.carAt(state.activeCar).stats.observed_fraction * 100, 1),
              "%",
            ],
          ]
        : [
            ["Duration", num(state.data.duration, 1), "s"],
            ["Frames", state.data.frames],
            ["Frame rate", num(state.data.fps, 1), "fps"],
          ],
    );
    const summary = tracked
      ? tab(
          ["Car", "Laps", "Best lap", "Observed"],
          state.data.cars.map((car, i) =>
            row(
              [
                desk.label(i),
                car.laps.length,
                num(desk.raceBest(i)?.total),
                num(car.stats.observed_fraction * 100, 1) + "%",
              ],
              ["selectCar", i],
              i === state.activeCar,
              desk.cols[i],
            ),
          ),
          "tight",
        )
      : "";
    const times = lapsTotal
      ? tab(
          ["Car", "Lap", "Time", "Missed frames"],
          state.data.cars.flatMap((car, i) =>
            car.laps.map((l, j) =>
              row(
                [
                  desk.label(i),
                  l.n + (l.est ? " ≈" : ""),
                  num(l.total),
                  l.miss,
                ],
                ["jumpToLap", i, j],
                false,
                desk.cols[i],
                "lap" + i + j,
              ),
            ),
          ),
          "tight",
        )
      : add("No complete laps");
    const side = block(
      head("Run report") +
        summary +
        head("Lap times", lapsTotal ? "Select a lap to jump" : "") +
        '<div class="block">' +
        times +
        "</div>" +
        (!tracked
          ? add(
              btn("Choose cars", ["leave", "select"]) +
                " " +
                btn("Track setup", ["leave", "scale"]),
              "detail",
            )
          : ""),
    );
    const top = state.page === 2 && tracked ? desk.cameraPanels() : cameraView;
    const panels = split("1fr 35%", "1fr", [
      top,
      tracked && state.data.image && state.page === 2
        ? block(head("Bird’s eye view") + canvas("bird"))
        : side,
    ]);
    const graph = block(
      head("Speed", state.unit) + canvas("chart", "interact"),
    );
    desk.main(
      "1fr",
      state.data.hasSpeed ? "auto 1fr minmax(132px,25%) auto" : "auto 1fr auto",
      stats + panels + (state.data.hasSpeed ? graph : "") + message,
    );
    desk.player();
  }
  function jumpToLap(i, j) {
    state.activeCar = i;
    state.frame = clamp(
      desk.frameAt(desk.lapsFor(i)[j].start),
      state.data.first,
      state.data.last,
    );
    desk.go(2);
  }
  function speedAt(i) {
    return num(desk.speed(desk.currentSample(i)?.speed), 1);
  }
  function paintTimeline() {
    desk.put(
      "where",
      desk.frameTime(state.frame) + " / " + num(state.data.duration) + " s",
    );
    desk.$("slider").value = state.frame;
    if (!state.data.cars.length) return;
    const speed = speedAt(state.activeCar);
    desk.put("speed", speed);
    const j = desk.lapIndexAt(state.activeCar, state.frame);
    desk.put("nowLap", j < 0 ? "—" : desk.lapsFor(state.activeCar)[j].n);
    if (state.page === 2)
      state.data.cars.forEach((_, i) => {
        const value = i === state.activeCar ? speed : speedAt(i);
        desk.put("rfocus" + i, value + " " + state.unit);
      });
    if (desk.$("bird")) desk.overhead("bird");
    const selected = desk.$("lap" + state.activeCar + j);
    const prev = root.querySelector("tr[id^=lap].sel");
    if (selected !== prev) {
      prev?.classList.remove("sel");
      selected?.classList.add("sel");
    }
    const chart = desk.$("chart");
    if (!chart) return;
    const [ctx, w, h] = desk.setup(chart);
    const cache = chart.background;
    if (
      !cache ||
      cache.width !== chart.width ||
      cache.height !== chart.height
    ) {
      const layer = env.document.createElement("canvas");
      layer.width = chart.width;
      layer.height = chart.height;
      const pen = layer.getContext("2d");
      pen.setTransform(ctx.getTransform());
      drawTimeline(chart, pen, w, h);
      chart.background = layer;
    }
    ctx.drawImage(chart.background, 0, 0, w, h);
    const x =
      45 +
      ((w - 70) * (state.frame - state.data.first)) /
        Math.max(1, state.data.last - state.data.first);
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
  }

  return { timelinePage, jumpToLap, paintTimeline, drawTimeline };
}
