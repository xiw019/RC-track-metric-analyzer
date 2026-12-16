import { useState } from "react";
import type { Car, Result } from "../types";
import { savedBoxes } from "../library/drafts";
import type { EditorState } from "../library/recording";

export function useCarSelection({ draft }: EditorState, result: Result | null) {
  const [cars, setCars] = useState<Car[]>(
    () => draft?.cars ?? (result ? savedBoxes(result) : []),
  );
  const [active, setActive] = useState(draft?.active ?? cars[0]?.id ?? 0);
  const [boxTool, setBoxTool] = useState<{ frame: number; id?: number } | null>(
    null,
  );
  const redraw = cars.find((c) => c.id === boxTool?.id);
  const focus = result?.cars.find((c) => c.id === active) ?? result?.cars[0];
  const renameSelected = (id: number, name: string) =>
    setCars((current) =>
      current.map((c) => (c.id === id ? { ...c, name } : c)),
    );

  function removeCar(id: number) {
    setBoxTool(null);
    const rest = cars.filter((c) => c.id !== id);
    setCars(rest);
    if (active === id) setActive(rest[0]?.id ?? 0);
  }
  function restoreCars(data: Result) {
    setActive(data.cars[0]?.id ?? 0);
    setCars(savedBoxes(data));
  }
  return {
    cars,
    setCars,
    active,
    setActive,
    boxTool,
    setBoxTool,
    redraw,
    focus,
    removeCar,
    renameSelected,
    restoreCars,
  };
}
