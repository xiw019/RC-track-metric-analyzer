import { elapsedAt, positionAt } from "./alignment.ts";
import { displaySpeed } from "../../replay/speedColors.ts";

// The lap axis spans 201 distance samples. Frame numbers stay absolute, even
// when replay starts part way through the recording.
export const clamp = (n, low = 0, high = 200) =>
  Math.min(high, Math.max(low, n));
export const sec = (x) => Math.min(3, 1 + Math.floor((x * 3) / 200));
export const num = (v, precision = 3) =>
  Number.isFinite(v) ? v.toFixed(precision) : "—";
export const sg = (v) => (v < 0 ? "−" : "+") + num(Math.abs(v));

// Read-only projections shared by the playback clock and the chart renderers.
// Car indices refer to the recording, while slots index the selected laps.
export function createMeasurements(state) {
  const speed = (value) => displaySpeed(value, state.unit);
  const frameAt = (seconds) => Math.round(state.data.fps * seconds);
  const frameTime = (frame) => num(frame / state.data.fps);
  const carAt = (index) => state.data.cars[index];
  const lapsFor = (index) => carAt(index).laps;
  // Each mounted car is a private copy with fixed laps. Charts read this index per point.
  function fastestIndex(index) {
    const car = carAt(index);
    return car.fastest ??= car.laps.reduce(
      (best, lap, i) => lap.total < car.laps[best].total ? i : best,
      0,
    );
  }
  const raceBest = (index) => lapsFor(index)[fastestIndex(index)];
  const lapRows = () => state.data.cars.flatMap((car, i) =>
    car.laps.map((l, j) => ({ i, j, l })),
  );
  const selectedLap = (slot) => {
    const { car, lap } = state.selection[slot];
    return lapsFor(car)[lap];
  };
  const selectedCar = (slot) => carAt(state.selection[slot].car);
  const lapName = (slot) => selectedCar(slot).name + " L" + selectedLap(slot).n;
  const currentSample = (index, frame = state.frame) =>
    carAt(index).samples.atFrame(clamp(frame, 0, state.data.frames - 1));
  const lapIndexAt = (index, frame = state.frame) => {
    const time = frame / state.data.fps;
    return lapsFor(index).findIndex(
      (lap) => time >= lap.start && time < lap.end,
    );
  };
  const elapsed = (slot, x) => elapsedAt(selectedLap(slot), x);
  const loc = (slot, x = state.q) =>
    frameAt(selectedLap(slot).start + elapsed(slot, x));
  const diff = (x) => elapsed(0, x) - elapsed(1, x);
  const byTime = (time) => positionAt(selectedLap(0), time);
  return {
    speed,
    frameAt,
    frameTime,
    carAt,
    lapsFor,
    fastestIndex,
    raceBest,
    lapRows,
    selectedLap,
    selectedCar,
    lapName,
    currentSample,
    lapIndexAt,
    elapsed,
    loc,
    diff,
    byTime,
  };
}
