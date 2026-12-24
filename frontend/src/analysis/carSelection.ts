import type { Result } from "../types";
import type { DraftCar } from "../library/drafts";

export function reportBoxes(result: Result): DraftCar[] {
  return result.cars.map(({ id, name, bbox }) => ({ id, name, bbox, reportId: id }));
}

type Selection = {
  cars: DraftCar[];
  active: number;
  boxTool: { frame: number; id?: number } | null;
};

type Edit =
  | { type: "replace"; cars: DraftCar[]; active?: number }
  | { type: "focus" | "remove"; id: number }
  | { type: "rename"; id: number; name: string; previous?: string }
  | { type: "begin"; frame: number; id?: number }
  | { type: "cancel" };

// Only the pending boxes can own the active selection or a redraw.
export function carSelection(cars: DraftCar[] = [], active?: number): Selection {
  return {
    cars,
    active: cars.find((car) => car.id === active)?.id ?? cars[0]?.id ?? 0,
    boxTool: null,
  };
}

export function editCars(state: Selection, edit: Edit): Selection {
  const { cars, active, boxTool } = state;
  if (edit.type === "replace") return carSelection(edit.cars, edit.active);
  if (edit.type === "cancel") return boxTool ? { ...state, boxTool: null } : state;

  const { id } = edit;
  if (id !== undefined && !cars.some((car) => car.id === id)) return state;
  switch (edit.type) {
    case "begin":
      return { cars, active: id ?? active, boxTool: { frame: edit.frame, id } };
    case "focus":
      return { cars, active: edit.id, boxTool: null };
    case "remove":
      return carSelection(cars.filter((car) => car.id !== id), active);
    case "rename": {
      const car = cars.find((item) => item.id === id)!;
      // A report rename only propagates to a box still using its inherited name.
      if (edit.previous !== undefined && (car.reportId !== id || car.name !== edit.previous))
        return state;
      if (car.name === edit.name) return state;
      return {
        ...state,
        cars: cars.map((item) => item === car ? { ...item, name: edit.name } : item),
      };
    }
  }
}
