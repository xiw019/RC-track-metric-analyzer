import { createContext, useContext, useState, type ReactNode } from "react";
import { displayUnit, type SpeedUnit } from "./speedColors";

const key = "rc-track-studio.replay-display.v1";

function readUnit() {
  try {
    return displayUnit(JSON.parse(localStorage.getItem(key) ?? "null"));
  } catch {
    return displayUnit();
  }
}

const DisplayContext = createContext<{ unit: SpeedUnit; setUnit: (unit: SpeedUnit) => void }>({
  unit: displayUnit(),
  setUnit: () => {},
});

export const useReplayDisplay = () => useContext(DisplayContext);

export function ReplayDisplay({ children }: { children: ReactNode }) {
  const [unit, setUnit] = useState(readUnit);
  function change(unit: SpeedUnit) {
    setUnit(unit);
    try {
      localStorage.setItem(key, JSON.stringify({ unit }));
    } catch {
      // The units still change for this visit with storage disabled.
    }
  }
  return (
    <DisplayContext.Provider value={{ unit, setUnit: change }}>
      {children}
    </DisplayContext.Provider>
  );
}
