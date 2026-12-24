import type { Car, Video } from "../types";
import type { DraftCar } from "../library/drafts";
import type { Mode } from "../flow/navigation";

export type Suggestion = {
  bbox: Car["bbox"];
  score: number;
  x: number;
  y: number;
};

export const maxCars = 6;

export function nextCarId(cars: Pick<Car, "id">[]) {
  const used = new Set(cars.map((car) => car.id));
  let id = 1;
  while (used.has(id)) id++;
  return id;
}

// Once a range or car anchors the selection, new boxes belong on its start frame.
export function selectionFrame(
  frame: number,
  start: number,
  ranged: boolean,
  carCount: number,
) {
  return ranged || carCount > 0 ? start : frame;
}

export function scanAtFrame<T extends { frame: number }>(search: T | null, frame: number) {
  return search?.frame === frame ? search : null;
}

export function visibleScan<T extends { frame: number }>(
  search: T | null,
  frame: number,
  scanFrame: number,
  mode: Mode,
  playing: boolean,
  drawing: boolean,
): T | null {
  if (playing || drawing || mode !== "select" || frame !== scanFrame) return null;
  return scanAtFrame(search, frame);
}

export type SelectionState = {
  count: number;
  finding: boolean;
  redraw?: string;
  drawing: boolean;
  awayFromStart: boolean;
};

export function selectionHint(state: SelectionState) {
  if (state.redraw !== undefined)
    return `Draw a new box around ${state.redraw}. Press Esc to cancel.`;
  if (state.drawing)
    return "Draw a tight box around the new car or click its centre. Press Esc to cancel.";
  if (state.count >= maxCars)
    return "All six cars are selected. Remove one to add another.";
  if (state.finding)
    return "Looking for cars. You can switch to manual selection now.";
  if (state.awayFromStart && state.count)
    return "Choose Add manually to return to the starting frame and keep your cars.";
  return "Click a car or draw a box around it. Repeat for each car you want to follow.";
}

export function followLabel(count: number, start: number, resume: boolean) {
  if (resume) return "Resume from F" + start;
  if (!count) return "Pick a car to follow";
  return `Follow ${count} ${count === 1 ? "car" : "cars"}`;
}

// A hand drawn box and a detection rarely have identical centres. Require
// each centre to fall inside the other box, so adjacent cars stay separate.
function sameCar(
  [x, y, w, h]: Car["bbox"],
  [u, v, a, b]: Car["bbox"],
) {
  return (
    Math.abs(x + w / 2 - u - a / 2) < Math.min(w, a) / 2 &&
    Math.abs(y + h / 2 - v - b / 2) < Math.min(h, b) / 2
  );
}

export function selectionTarget(cars: Car[], box: Car["bbox"]) {
  return cars.find((car) => sameCar(car.bbox, box));
}

export function placeSelection({
  video: { width, height }, cars, sameFrame, redraw, prior, x, y, box, detected,
}: {
  video: Pick<Video, "width" | "height">;
  cars: DraftCar[];
  sameFrame: boolean;
  redraw?: Car | null;
  prior?: Pick<Car, "id" | "name">;
  x: number;
  y: number;
  box?: Car["bbox"];
  detected?: boolean;
}) {
  const editing = sameFrame && !detected ? redraw : undefined;
  if (!box) {
    const w = Math.min(editing?.bbox[2] ?? 40, width);
    const h = Math.min(editing?.bbox[3] ?? 28, height);
    box = [
      Math.max(0, Math.min(x - w / 2, width - w)),
      Math.max(0, Math.min(y - h / 2, height - h)),
      w,
      h,
    ];
  }
  return sameFrame ? placeCar(cars, box, editing?.id, prior) : placeCar([], box);
}

// Focusing a car never grants permission to replace its box.
export function placeCar(
  cars: DraftCar[],
  bbox: Car["bbox"],
  redrawId?: number,
  prior?: Pick<Car, "id" | "name">,
) {
  const editing = cars.find((car) => car.id === redrawId);
  if (redrawId !== undefined && !editing)
    return { error: "Select the car you want to adjust." };
  const duplicate = cars.find((car) => car.id !== redrawId && sameCar(car.bbox, bbox));
  if (duplicate) {
    if (editing) return { error: "That box belongs to " + duplicate.name + ". Draw a box around " + editing.name + "." };
    return { cars, active: duplicate.id };
  }
  if (editing) {
    return {
      cars: cars.map((car) => car === editing ? { ...car, bbox } : car),
      active: editing.id,
    };
  }
  if (cars.length >= maxCars) return { error: "You can select up to six cars." };
  const seed = !cars.length ? prior : undefined;
  const id = seed?.id ?? nextCarId(cars);
  const name = seed?.name ?? "Car " + String(id).padStart(2, "0");
  const added: DraftCar = { id, name, bbox };
  if (seed) added.reportId = seed.id;
  return { cars: [...cars, added].sort((a, b) => a.id - b.id), active: id };
}

export function cropForCar(
  [x, y, w, h]: Car["bbox"],
  width: number,
  height: number,
) {
  const crop = Math.min(width, height * 2, Math.max(w * 1.55, h * 2.6));
  const left = Math.max(0, Math.min(width - crop, x + w / 2 - crop / 2));
  const top = Math.max(0, Math.min(height - crop / 2, y + h / 2 - crop / 4));
  return [left, top, crop, crop / 2].join(" ");
}
