import type { Mode } from "../flow/navigation";
import type { GridSearch } from "../calibration/gridSearch";

export const steps = ["Video", "Scale", "Cars", "Finish", "Run analysis"] as const;
export type Step = (typeof steps)[number];

export type Progress = {
  mode: Mode;
  longVideo: boolean;
  clipped: boolean;
  trackGuided: boolean;
  returnToReport: boolean;
  ranged: boolean;
  grid: GridSearch["kind"];
  corners: number;
  calibrated: boolean;
  finishPoints: number;
  lineSaved: boolean;
  changed: boolean;
  lineChanged: boolean;
  cars: number;
  tracking: boolean;
  laps: number;
  detector: boolean;
};

type Hint = {
  step: Step;
  text: string;
  action?: "range" | "grid" | "finish" | "track";
  label?: string;
};

// Follow the current recording. Reading a page never marks a task as done.
export function nextHint(p: Progress, keepFull: boolean): Hint {
  if (p.tracking) {
    if (p.calibrated && !p.lineSaved)
      return {
        step: "Finish",
        text: "Choose Place the line while Studio follows the cars, or add it later in Run analysis.",
      };
    return {
      step: "Cars",
      text: "Studio is following the cars. Run analysis will open when tracking finishes.",
    };
  }

  if (p.mode === "finish" || p.finishPoints === 1 || (p.lineChanged && p.mode !== "scale"))
    return {
      step: "Finish",
      text: "Mark both edges of one lane in the same frame, then save the finish line.",
      ...(p.mode !== "finish" && { label: "Finish marking", action: "finish" }),
    };

  if (p.mode === "review" && !p.changed) {
    if (!p.lineSaved)
      return {
        step: "Finish",
        text: p.calibrated
          ? "Drag across a clear straight on the map. Saving the line times every car from its existing path."
          : "Use the camera view to mark one lane. You can time laps without a floor grid.",
        label: "Place the line",
        action: "finish",
      };
    if (!p.laps)
      return {
        step: "Finish",
        text: "Check for two crossings in the same direction. Move the line away from obstructions or extend the interval in Cars.",
        label: "Check line",
        action: "finish",
      };
    if (!p.calibrated)
      return {
        step: "Run analysis",
        text: "Select a bar in Laps to watch a lap. Add a floor scale for speed and the overhead view.",
        label: "Map the track",
        action: "grid",
      };
    return {
      step: "Run analysis",
      text: "Open Run overview to replay the recording. Choose a row for one lap or check several laps and select Compare laps.",
    };
  }

  if (p.mode === "scale" || p.changed) {
    if (p.grid === "searching")
      return {
        step: "Scale",
        text: "RCP Tile Detection is calibrating the floor. Wait for the map or the four corner prompts.",
      };
    if (p.trackGuided && p.calibrated && !p.changed)
      return {
        step: "Scale",
        text: "Check one tile near the camera and another at the far end. If each fills one square, continue.",
        action: "track",
        label: p.returnToReport ? "Back to Run analysis" : "Choose cars",
      };
    if (p.trackGuided && p.grid === "ready")
      return { step: "Scale", text: "Studio is building the overhead view. Check the grid when the map appears." };
    if (p.grid === "ready")
      return {
        step: "Scale",
        text: "Drag a point to the seam crossing it belongs to. Review the grid before saving.",
      };
    return {
      step: "Scale",
      text: p.corners === 4
        ? "Check the width and height, then save the calibration to update the map."
        : "Start at the top left of a rectangle. Mark all four corners clockwise and count tiles across and down.",
      ...(p.mode !== "scale" && { label: "Open calibration", action: "grid" }),
    };
  }

  if (p.longVideo && !p.ranged && !keepFull && !p.cars)
    return {
      step: "Cars",
      text: "Choose First 30 s for a quick test or press I and O to mark a section before picking cars.",
      action: "range",
      label: p.clipped ? "Keep full clip" : "Keep full video",
    };
  return {
    step: "Cars",
    text: p.cars
      ? "Check the names and interval, then choose Follow. You can set the finish line while tracking runs."
      : p.detector
        ? "Select Follow this car on each card you want. Draw a box around any missing car."
        : "Pause on a clear starting frame and draw a tight box around each car.",
  };
}
