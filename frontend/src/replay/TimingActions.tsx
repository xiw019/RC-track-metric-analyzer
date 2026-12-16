import {
  Braces,
  Download,
  FileSpreadsheet,
  Flag,
  Grid3X3,
  Pentagon,
  Route,
} from "lucide-react";
import Popup from "../Popup";
import type { ResultCar } from "../types";
import { lapTable } from "./records";
import "./review-tools.css";

type Props = {
  cars: ResultCar[];
  fps: number;
  base: string;
  locked: boolean;
  onFinish?: () => void;
  onLimits?: () => void;
  onGrid?: () => void;
};

function exportLaps(cars: ResultCar[], fps: number) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([lapTable(cars, fps)], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "laps.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

export function TimingActions({
  cars,
  fps,
  base,
  locked,
  onFinish,
  onLimits,
  onGrid,
}: Props) {
  return (
    <div className="td-actions">
      <Popup
        name="track-menu"
        label={
          <>
            <Route size={16} />
            <span>Track</span>
          </>
        }
      >
        <button type="button" disabled={locked || !onFinish} onClick={onFinish}>
          <Flag size={17} />
          <span>
            Move the finish line
            <small>Lap times update at once</small>
          </span>
        </button>
        <button type="button" disabled={locked || !onLimits} onClick={onLimits}>
          <Pentagon size={17} />
          <span>
            Track limits
            <small>Mark where cars can drive</small>
          </span>
        </button>
        <button type="button" disabled={locked || !onGrid} onClick={onGrid}>
          <Grid3X3 size={17} />
          <span>
            Adjust the grid
            <small>If speeds look wrong</small>
          </span>
        </button>
      </Popup>
      <Popup
        name="downloads"
        label={
          <>
            <Download size={16} />
            <span>Export</span>
          </>
        }
      >
        <button type="button" onClick={() => exportLaps(cars, fps)}>
          <FileSpreadsheet size={17} /> Lap times <small>CSV</small>
        </button>
        <a href={"/api" + base + "/export/csv"} download>
          <FileSpreadsheet size={17} />
          Frame data <small>CSV</small>
        </a>
        <a href={"/api" + base + "/export/json"} download>
          <Braces size={17} />
          Full analysis <small>JSON</small>
        </a>
      </Popup>
    </div>
  );
}
