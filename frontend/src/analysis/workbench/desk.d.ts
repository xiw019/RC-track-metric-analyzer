import type { Mode } from "../../flow/navigation";
import type { AnalysisChoice } from "../../activity/model";
import type { SpeedUnit } from "../../replay/speedColors";
import type { recordingSession } from "./session";
import type { replayHistory } from "./history";

export type DeskInput = {
  data: ReturnType<typeof recordingSession>;
  library: AnalysisChoice[];
  choose: (id: string) => void;
  exit: (mode: Mode, frame: number) => void;
  onActivities: () => void;
  onRunData: () => void;
  display: ReturnType<ReturnType<typeof replayHistory>> & {
    generateCircuit: typeof import("../../replay/circuitLayer").generateCircuit;
    drawCircuit: typeof import("../../replay/circuitLayer").drawCircuit;
    toggleLanguage: () => void;
    tr: (text: string) => string;
    unit: SpeedUnit;
    setUnit: (next: SpeedUnit) => void;
  };
};

export function createDesk(root: ShadowRoot): {
  mount(input: DeskInput): void;
  dispose(): void;
  update(library: AnalysisChoice[], unit: SpeedUnit): void;
};
