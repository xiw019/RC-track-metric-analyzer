import { useState } from "react";
import type { EditorSource } from "../library/recording";
import type { Car, Result, ResultCar } from "../types";
import type { Mode } from "../replay/RacePlayer";

type Props = {
  source: EditorSource;
  mode: Mode;
  result: Result | null;
  setResult: (r: Result) => void;
  cars: Car[];
  active: number;
  focus?: ResultCar;
  start: number;
  correcting: boolean;
  renameSelected: (id: number, name: string) => void;
  setPlaying: (p: boolean) => void;
};
export function useCarName({
  source,
  mode,
  result,
  setResult,
  cars,
  active,
  focus,
  start,
  correcting,
  renameSelected,
  setPlaying,
}: Props) {
  const selectedCar = cars.find((c) => c.id === active);
  const [renaming, setRenaming] = useState(false);
  const nameTarget = mode === "review" ? focus : selectedCar;
  const original = result?.cars.find((c) => c.id === nameTarget?.id);
  // A new interval may reuse the same slot for a completely different car.
  const sameSelection =
    !!original &&
    cars.some(
      (c) =>
        c.id === original.id &&
        (correcting ||
          (start === result?.start_frame &&
            c.bbox.every((v, i) => v === original.bbox[i]))),
    );
  const savedName = mode === "review" || sameSelection;
  function openName() {
    setPlaying(false);
    setRenaming(true);
  }
  async function saveName(name: string) {
    if (!nameTarget) return;
    const id = nameTarget.id;
    if (savedName && result) {
      await source.request("/cars/" + id, {
        method: "PATCH",
        body: JSON.stringify({ name }),
      });
      setResult({
        ...result,
        cars: result.cars.map((c) => (c.id === id ? { ...c, name } : c)),
      });
    }
    if (mode === "select" || sameSelection) renameSelected(id, name);
  }
  return { renaming, setRenaming, nameTarget, savedName, openName, saveName };
}
