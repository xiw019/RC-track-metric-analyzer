import type { Mode } from "../replay/RacePlayer";
import type { GridSearch } from "../calibration/gridSearch";

export const steps = ["Video", "Scale", "Finish", "Cars", "Replay"] as const;
export type Step = (typeof steps)[number];

export type Progress = {
  mode: Mode;
  longVideo: boolean;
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
  if (p.tracking)
    return {
      step: "Cars",
      text: "Tracking is running. Replay opens when the results are ready.",
    };

  if (
    p.mode === "finish" ||
    p.finishPoints === 1 ||
    (p.lineChanged && p.mode !== "scale")
  )
    return {
      step: "Finish",
      text: "Mark both edges of one lane in the same frame, then save. Two passes in the same direction count as a lap.",
      ...(p.mode !== "finish" && { label: "Finish marking", action: "finish" }),
    };

  if (p.mode === "review" && !p.changed) {
    if (!p.calibrated)
      return {
        step: "Replay",
        text: "Add a scale to see the overhead path, speed and G meter.",
        label: "Open calibration",
        action: "grid",
      };
    if (!p.lineSaved)
      return {
        step: "Replay",
        text: "Draw a finish line using the saved path. Studio can time laps without tracking again.",
        label: "Place line",
        action: "finish",
      };
    return {
      step: "Replay",
      text: p.laps
        ? "Select a time in Car records to replay a lap. Click the speed chart to inspect a turn."
        : "No lap for this car yet. Check for two crossings in the same direction within the selected range.",
      ...(!p.laps && { label: "Check line", action: "finish" }),
    };
  }

  if (
    p.mode === "select" &&
    p.longVideo &&
    !p.ranged &&
    !keepFull &&
    !p.cars &&
    !p.calibrated &&
    !p.lineSaved &&
    !p.corners
  )
    return {
      step: "Video",
      text: "Pause with the cars in view. Try 30 s under Analysis range, or use I and O to mark a longer section.",
      action: "range",
      label: "Keep full video",
    };

  if (p.mode === "scale" || p.changed || (!p.calibrated && !p.lineSaved)) {
    if (p.mode === "scale" && p.calibrated && !p.changed && p.grid === "manual")
      return p.lineSaved
        ? {
            step: "Cars",
            text: "Scale and finish line saved. Choose cars on the first frame of your range.",
            action: "track",
            label: "Select cars",
          }
        : finishHint;
    if (p.grid === "searching")
      return {
        step: "Scale",
        text: "Studio is checking for tile seams. Wait for a grid or mark a rectangle by hand in Calibrate.",
      };
    if (p.grid === "ready")
      return {
        step: "Scale",
        text: "Check that one square covers one 50 cm tile. Drag marks onto seam crossings before saving.",
        action: "grid",
        label: "Open grid review",
      };
    return {
      step: "Scale",
      text:
        p.corners === 4
          ? "Check the width and height, then save the calibration to generate the overhead view."
          : "Mark four corners clockwise from the top left. Count tiles across and down, or choose Custom size for meters.",
      ...(p.mode !== "scale" && { label: "Open calibration", action: "grid" }),
    };
  }

  if (!p.lineSaved) return finishHint;
  return {
    step: "Cars",
    text: p.cars
      ? "Check the names, boxes and duration. Press the green tracking button when you are ready."
      : p.detector
        ? "Pause at the start. Choose Find cars and select a thumbnail for each car, or draw a box yourself."
        : "Pause at the start. Draw a box around one car, then choose Add car for another.",
  };
}

const finishHint: Hint = {
  step: "Finish",
  text: "On the overhead map, drag across one lane where each car passes once per lap. Save the line.",
  action: "finish",
  label: "Place line",
};
