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
import type { EditorReport, EditorSource } from "../library/recording";
import { lapTable } from "./records";
import "./review-tools.css";

type Props = {
  report: EditorReport;
  fps: number;
  source: EditorSource;
  task: (action: () => Promise<void>) => void;
  locked: boolean;
  onFinish?: () => void;
  onLimits?: () => void;
  onGrid?: () => void;
};

function saveFile(file: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

export function TimingActions({
  report,
  fps,
  source,
  task,
  locked,
  onFinish,
  onLimits,
  onGrid,
}: Props) {
  function exportLaps() {
    const csv = new Blob([lapTable(report.cars, fps)], { type: "text/csv;charset=utf-8" });
    saveFile(csv, "laps.csv");
  }
  function download(format: "csv" | "json") {
    task(async () => {
      const file = await source.download(report, format);
      saveFile(file, format === "json" ? "session.json" : "trajectory.csv");
    });
  }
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
        disabled={locked}
        label={
          <>
            <Download size={16} />
            <span>Export</span>
          </>
        }
      >
        <button type="button" onClick={exportLaps}>
          <FileSpreadsheet size={17} /> Lap times <small>CSV</small>
        </button>
        <button type="button" onClick={() => download("csv")}>
          <FileSpreadsheet size={17} />
          Frame data <small>CSV</small>
        </button>
        <button type="button" onClick={() => download("json")}>
          <Braces size={17} />
          Full analysis <small>JSON</small>
        </button>
      </Popup>
    </div>
  );
}
