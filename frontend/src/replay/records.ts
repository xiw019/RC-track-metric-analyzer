import type { Lap, ResultCar } from "../types";

export function fastest(car: Pick<ResultCar, "laps">) {
  let best: Lap | undefined;
  for (const lap of car.laps) {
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
