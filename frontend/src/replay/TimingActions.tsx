import {
  Braces,
  Download,
  FileSpreadsheet,
  Flag,
  Grid3X3,
  Route,
} from "lucide-react";
import Popup from "../Popup";
import type { EditorReport, EditorSource } from "../library/recording";
import { saveFile, saveCsv } from "./download";
import { lapTable } from "./records";
import "./review-tools.css";

type Props = {
  report: EditorReport;
  fps: number;
  source: EditorSource;
  task: (action: () => Promise<void>) => void;
  locked: boolean;
  onFinish?: () => void;
  onGrid?: () => void;
};

export function TimingActions({
  report,
  fps,
  source,
  task,
  locked,
  onFinish,
  onGrid,
}: Props) {
  function exportLaps() {
    saveCsv("laps", lapTable(report.cars, fps));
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
        <button type="button" disabled={!report.cars.some((car) => car.laps.length)} onClick={exportLaps}>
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
