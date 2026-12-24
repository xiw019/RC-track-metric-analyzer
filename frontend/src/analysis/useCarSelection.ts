import { useReducer } from "react";
import type { Result } from "../types";
import type { DraftCar } from "../library/drafts";
import type { EditorState } from "../library/recording";
import { carSelection, editCars, reportBoxes } from "./carSelection";

export function useCarSelection({ draft }: EditorState, result: Result | null) {
  const [state, dispatch] = useReducer(editCars, draft, (setup) =>
    carSelection(setup?.cars ?? (result ? reportBoxes(result) : []), setup?.active),
  );
  return {
    ...state,
    redraw: state.cars.find((car) => car.id === state.boxTool?.id),
    removeCar: (id: number) => dispatch({ type: "remove", id }),
    renameSelected: (id: number, name: string) => dispatch({ type: "rename", id, name }),
    syncSavedName: (id: number, previous: string, name: string) =>
      dispatch({ type: "rename", id, previous, name }),
    restoreCars: (data: Result) => dispatch({ type: "replace", cars: reportBoxes(data) }),
    clearCars: () => dispatch({ type: "replace", cars: [] }),
    focusSelection: (id: number) => dispatch({ type: "focus", id }),
    beginBox: (frame: number, id?: number) => dispatch({ type: "begin", frame, id }),
    cancelBox: () => dispatch({ type: "cancel" }),
    acceptSelection: ({ cars, active }: { cars: DraftCar[]; active: number }) =>
      dispatch({ type: "replace", cars, active }),
  };
}
