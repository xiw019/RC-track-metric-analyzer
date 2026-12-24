import type { recordingSession } from "./session";
import type { LapKey } from "./selection";

type Run = ReturnType<typeof recordingSession>;
type Bookmark = { selection: LapKey[]; position: number; frame: number };
type Saved = { bookmark: Bookmark; timing: string };

// Retain small numeric bookmarks only for the lifetime of the Studio window.
// Never keep the player, its media, or its measurement arrays alive.
export function replayHistory() {
  const saved = new Map<string, Saved>();
  return (run: Run, key = run.key) => {
    const timing = JSON.stringify([
      run.first,
      run.last,
      run.revision,
      run.cars.map((car) => [car.id, car.laps.map((l) => [l.n, l.start, l.end])]),
    ]);
    const prior = saved.get(key);
    if (run.basic || prior?.timing !== timing) saved.delete(key);
    return {
      bookmark: saved.get(key)?.bookmark,
      remember({ selection, position, frame }: Bookmark) {
        saved.delete(key);
        if (selection.length) {
          saved.set(key, {
            bookmark: {
              selection: Array.from(selection, ({ car, lap }) => ({
                car,
                lap,
              })),
              position,
              frame,
            },
            timing,
          });
          if (saved.size > 32) saved.delete(saved.keys().next().value!);
        }
      },
    };
  };
}
