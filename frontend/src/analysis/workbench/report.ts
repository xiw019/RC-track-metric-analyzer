import type { Mode } from "../../flow/navigation";
import type { SpeedUnit } from "../../replay/speedColors";
import type { recordingSession } from "./session";
import type { replayHistory } from "./history";
import { createRenderer } from "./renderer.js";
import { fastest, promote, rankLaps, toggle, type LapKey } from "./selection.ts";

export type DeskInput = {
  data: ReturnType<typeof recordingSession>;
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

export type Lap = DeskInput["data"]["cars"][number]["laps"][number];
export type ReportState = {
  data: DeskInput["data"];
  settings: DeskInput["display"];
  unit: SpeedUnit;
  laps: ReturnType<typeof rankLaps<Lap>>;
  selection: LapKey[];
  channels: number[];
  activeCar: number;
  page: number;
  frame: number;
  q: number;
  rate: number;
  distanceSync: boolean;
  follow: boolean;
  boxes: boolean;
  trackLayer: number;
};

// React refreshes on a user command. Animation ticks only update the canvas and readouts.
export function createReport(root: ShadowRoot, input: DeskInput, redraw: () => void, env = globalThis) {
  const { data, display } = input;
  const { cars, first, last, fps } = data;
  const prior = data.basic ? undefined : display.bookmark;
  const laps = rankLaps(cars);
  // Open on a car with a complete lap if there is one.
  const activeCar = prior?.selection[0].car ?? (laps.indices[0] >= 0 ? 0 : laps.order[0] ?? 0);
  const bound = (frame: number) => Math.min(last, Math.max(first, frame));
  const state: ReportState = {
    data, laps, settings: display, activeCar, unit: display.unit,
    frame: prior?.frame ?? (data.basic ? first : bound(Math.ceil(cars[activeCar].laps[laps.indices[activeCar]].start * fps))),
    selection: prior?.selection ?? [],
    q: prior?.position ?? 0,
    page: 1, rate: 0.5, trackLayer: 0, channels: [4, 0],
    distanceSync: true, follow: true, boxes: true,
  };
  const desk = createRenderer(root, state, env);
  const [video, reference] = desk.videos;
  function render() {
    desk.halt();
    desk.updateColors();
    if (!desk.selectedChannels().length) state.channels.unshift(4);
    if (state.page === 3 && state.selection.length > 1) {
      if (!reference.src) reference.src = video.src;
    } else if (reference.src) {
      reference.removeAttribute("src");
      reference.load();
    }
    redraw();
  }
  function pauseAndRemember() {
    desk.halt();
    const frame = desk.vf(0);
    if (!data.basic) display.remember({ selection: state.selection, position: state.q, frame });
    return frame;
  }
  function leaveComparison() {
    state.frame = desk.vf(0);
    state.activeCar = state.selection[0].car;
  }
  function selectLap(car: number, lap: number, current: boolean) {
    state.selection = [{ car, lap }];
    if (current && state.page === 3) return;
    state.q = current ? desk.byTime(state.frame / fps - desk.selectedLap(0).start) : 0;
  }
  function go(page: number) {
    if (page !== 1 && page !== (data.basic ? 2 : 3)) return;
    if (page === 3 && !state.selection.length) {
      const active = state.activeCar;
      const car = laps.indices[active] < 0 ? laps.order[0] : active;
      const lap = desk.lapIndexAt(car);
      const current = !!cars[car].laps[lap]?.aligned;
      selectLap(car, current ? lap : laps.indices[car], current);
    }
    if (state.page === 3 && page === 1) leaveComparison();
    state.page = page;
    render();
  }
  function setUnit(unit: SpeedUnit) {
    if (state.unit === unit) return;
    state.unit = unit;
    render();
  }
  try {
    video.src = "/api/videos/" + data.key + "/preview";
    if (data.image) desk.image.src = data.image;
    desk.updateColors();
  } catch (error) {
    desk.dispose();
    throw error;
  }
  return Object.assign(desk, {
    go, setUnit,
    runData() { desk.halt(); input.onRunData(); },
    openRow(id: string) {
      if (id === data.key) return go(1);
      pauseAndRemember();
      input.choose(id);
    },
    home() { pauseAndRemember(); input.onActivities(); },
    leave(mode: Mode) { input.exit(mode, pauseAndRemember()); },
    changeLanguage() { display.toggleLanguage(); desk.paint(); },
    changeRate(rate: number) { desk.halt(); state.rate = rate; },
    setUnits(index: number) {
      setUnit(index ? "mph" : "km/h");
      display.setUnit(state.unit);
    },
    selectCar(i: number) { state.activeCar = i; render(); },
    /** Metrics name a car "source/analysis/track" and a lap "car/number". */
    carIndex: (id: string) => cars.findIndex((car) => id === desk.carId(car)),
    lapId: ({ car, lap }: LapKey) => desk.carId(cars[car]) + "/" + cars[car].laps[lap].n,
    /** The recorded video with the speed timeline. A Run with a floor scale has an overview instead. */
    simple: () => state.page === 2 || !data.mapped,
    lapKey(lap: { car: string; number: number }): LapKey {
      const car = this.carIndex(lap.car);
      return { car, lap: cars[car].laps.findIndex((item) => item.n === lap.number) };
    },
    setLayer(i: number) { state.trackLayer = i; render(); },
    toggle(key: "distanceSync" | "follow" | "boxes") {
      state[key] = !state[key];
      render();
    },
    clear() { state.selection = []; render(); },
    toggleLap(car: number, lap: number) {
      if (!state.selection.length) state.q = 0;
      if (state.page === 3 && state.selection.length === 1) leaveComparison();
      state.selection = toggle(state.selection, { car, lap });
      if (!state.selection.length) state.page = 1;
      render();
    },
    promote(key: LapKey, slot: 0 | 1) {
      state.selection = promote(state.selection, key, slot);
      render();
    },
    singleLap(car: number, lap: number, current = false) {
      selectLap(car, lap, current);
      go(3);
    },
    quickCompare() { state.selection = fastest(laps); state.q = 0; go(3); },
    jumpToLap(car: number, lap: number) {
      state.activeCar = car;
      state.frame = bound(Math.round(cars[car].laps[lap].start * fps));
      go(data.basic ? 2 : 1);
    },
    inspect(sector: number, lap: number) {
      const car = state.activeCar;
      state.selection = [{ car, lap: laps.indices[car] }, { car, lap }];
      state.q = sector * 200 / 3;
      go(3);
    },
    channel(key: number) {
      if (state.channels.includes(key)) {
        if (desk.selectedChannels().length <= 1) return;
        state.channels = state.channels.filter((k) => k !== key);
      } else state.channels.push(key);
      render();
    },
  });
}
export type Report = ReturnType<typeof createReport>;
