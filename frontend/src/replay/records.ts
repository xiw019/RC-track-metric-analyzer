import type { Lap, ResultCar } from "../types";

// Playback starts at zero. The timing panel and charts keep the fractional
// time between the interpolated gate crossing and the first recorded frame.
export function lapElapsed(lap: Lap, frame: number, fps: number) {
  if (frame <= lap.start_frame) return 0;
  return frame > lap.end_frame ? lap.lap_time : crossingElapsed(lap, frame, fps);
}

export function crossingElapsed(lap: Lap, frame: number, fps: number) {
  if (frame === lap.end_frame) return lap.lap_time;
  const start = lap.start_time ?? lap.start_frame / fps;
  return Math.min(lap.lap_time, Math.max(0, frame / fps - start));
}

// The shared crossing belongs to the new lap, except during a single lap replay.
export function lapAt(car: Pick<ResultCar, "laps">, frame: number, selected?: Lap) {
  return (
    selected ??
    car.laps.find((l) => frame >= l.start_frame && frame < l.end_frame) ??
    car.laps.find((l) => frame === l.end_frame)
  );
}

export function fastest(car: Pick<ResultCar, "laps">, exceptNumber?: number) {
  let best: Lap | undefined;
  for (const lap of car.laps) {
    if (exceptNumber !== undefined && lap.lap_number === exceptNumber) continue;
    if (!best || lap.lap_time < best.lap_time) best = lap;
  }
  return best;
}

function nameCell(car: ResultCar) {
  const value = /^\s*[=+\-@]/.test(car.name) ? "'" + car.name : car.name;
  return '"' + value.replaceAll('"', '""') + '"';
}

export function lapTable(cars: ResultCar[], fps: number) {
  const rows = [
    "car_id,car_name,lap_number,start_frame,end_frame,start_s,end_s,lap_time_s,best,estimated,missing_frames",
  ];
  for (const car of cars) {
    const name = nameCell(car);
    const best = fastest(car);
    for (const lap of car.laps) {
      rows.push(
        [
          car.id,
          name,
          lap.lap_number,
          lap.start_frame,
          lap.end_frame,
          lap.start_time ?? lap.start_frame / fps,
          lap.end_time ?? lap.end_frame / fps,
          lap.lap_time,
          Number(best === lap),
          Number(!!lap.estimated),
          lap.missing_frames,
        ].join(","),
      );
    }
  }
  return rows.join("\r\n") + "\r\n";
}

export function carPathTable(car: ResultCar, fps: number, selected?: Lap) {
  const rows = [
    "car_id,car_name,frame,time_s,lap_number,lap_elapsed_s,lap_time_s,lap_estimated,observed,state,reidentified,x_px,y_px,x_m,y_m,speed_kmh",
  ];
  const name = nameCell(car);
  let index = 0;
  for (const sample of car.samples) {
    const { frame, observed } = sample;
    if (
      selected &&
      (frame < selected.start_frame || frame > selected.end_frame)
    )
      continue;
    while (index < car.laps.length && frame >= car.laps[index].end_frame)
      index++;
    const next = car.laps[index];
    const lap =
      selected ?? (next && frame >= next.start_frame ? next : undefined);
    rows.push(
      [
        car.id,
        name,
        frame,
        frame / fps,
        lap?.lap_number,
        lap && lapElapsed(lap, frame, fps),
        lap?.lap_time,
        lap && Number(!!lap.estimated),
        Number(observed),
        sample.state,
        Number(!!sample.reidentified),
        ...(observed
          ? [
              sample.x,
              sample.y,
              sample.world?.[0],
              sample.world?.[1],
              sample.speed,
            ]
          : ["", "", "", "", ""]),
      ].join(","),
    );
  }
  return rows.join("\r\n") + "\r\n";
}
