import { createContext, useContext, useState, type ReactNode } from "react";
import { displaySettings, type DisplaySettings } from "./speedColors";
import "./replay-display.css";

const key = "rc-track-studio.replay-display.v1";

function readSettings() {
  try {
    return displaySettings(JSON.parse(localStorage.getItem(key) ?? "null"));
  } catch {
    return displaySettings();
  }
}

const DisplayContext = createContext<
  DisplaySettings & { changeDisplay: (next: DisplaySettings) => void }
>({ ...displaySettings(), changeDisplay: () => {} });

export const useReplayDisplay = () => useContext(DisplayContext);

export function ReplayDisplay({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState(readSettings);
  function changeDisplay(next: DisplaySettings) {
    setSettings(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      // The offline player can still change units with storage disabled.
    }
  }
  return (
    <DisplayContext.Provider value={{ ...settings, changeDisplay }}>
      {children}
    </DisplayContext.Provider>
  );
}

export function PathModes() {
  const { mode, unit, changeDisplay } = useReplayDisplay();
  return (
    <div
      className="replay-choice"
      role="group"
      aria-label="Overhead path color"
    >
      <button
        type="button"
        aria-label="Absolute speed"
        title="Color the path by absolute speed"
        aria-pressed={mode === "speed"}
        onClick={() => changeDisplay({ mode: "speed", unit })}
      >
        Speed
      </button>
      <button
        type="button"
        aria-label="Acceleration trend"
        title="Show acceleration, steady speed and slowing"
        aria-pressed={mode === "trend"}
        onClick={() => changeDisplay({ mode: "trend", unit })}
      >
        Trend
      </button>
    </div>
  );
}

export function SpeedUnits() {
  const { mode, unit, changeDisplay } = useReplayDisplay();
  return (
    <div className="replay-choice" role="group" aria-label="Speed unit">
      {(["km/h", "mph"] as const).map((value) => (
        <button
          key={value}
          type="button"
          title={value === "mph" ? "Miles per hour" : "Kilometers per hour"}
          aria-pressed={unit === value}
          onClick={() => changeDisplay({ mode, unit: value })}
        >
          {value}
        </button>
      ))}
    </div>
  );
}
