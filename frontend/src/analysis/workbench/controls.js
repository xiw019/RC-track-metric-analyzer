import * as selection from "./selection.ts";
import { speedTicks, speedStops } from "../../replay/speedColors.ts";
import { small, chip, switcher } from "./markup.js";
import { clamp } from "./measurements.js";

export function createControls(desk) {
  const { state, root, env } = desk;

  function setUnits(index) {
    state.unit = index ? "mph" : "km/h";
    state.settings.setUnit(state.unit);
    desk.render();
  }
  function speedLegend() {
    return (
      speedTicks(state.data.ceiling, state.unit)
        .map((value, i) => chip(speedStops[i]) + value)
        .join("") +
      " " +
      state.unit
    );
  }
  function esc(value) {
    const span = env.document.createElement("span");
    span.textContent = value;
    return span.innerHTML;
  }
  function remember() {
    if (!state.data.basic)
      state.settings.remember?.({
        selection: state.selection,
        position: state.q,
        frame: state.page === 3 ? desk.vf(0) : state.frame,
      });
  }
  function openRow(i) {
    const item = state.runSources[i];
    if (item.id === state.data.key) go(1);
    else {
      desk.halt();
      // Keep the displayed selection consistent if loading fails or is cancelled.
      const select = root.querySelector("#ctx > select");
      if (select)
        select.value = String(
          state.runSources.findIndex((r) => r.id === state.data.key),
        );
      remember();
      state.choose(item.id);
    }
  }
  function leave(mode) {
    desk.halt();
    remember();
    state.exit(mode, state.page === 3 ? desk.vf(0) : state.frame);
  }
  const $ = (x) => root.getElementById(x),
    themeColor = (name) =>
      env
        .getComputedStyle(root.host)
        .getPropertyValue("--" + name)
        .trim(),
    G = themeColor("positive"),
    R = themeColor("negative"),
    W = themeColor("text"),
    A = themeColor("amber"),
    cols = [G, R, "#e59ed5", "#d6c5ff", "#ffce81", "#8ce2ea"];

  const tone = (v) => (v > 0 ? R : v < 0 ? G : W);
  const co = (slot) => colors[slot];
  let colors = [],
    paletteByLap = new Map();
  function updateColors() {
    const keys = state.selection.map(({ car, lap }) => car + ":" + lap);
    const retained = new Map(
      keys
        .filter((key) => paletteByLap.has(key))
        .map((key) => [key, paletteByLap.get(key)]),
    );
    const assigned = new Set(retained.values());
    colors = state.selection.map(({ car }, i) => {
      if (retained.has(keys[i])) return retained.get(keys[i]);
      let hue = assigned.size;
      let color = [cols[car], A, ...cols].find((x) => x && !assigned.has(x));
      while (!color || assigned.has(color))
        color = "hsl(" + ((hue++ * 137) % 360) + " 73% 68%)";
      assigned.add(color);
      retained.set(keys[i], color);
      return color;
    });
    paletteByLap = retained;
  }
  function unavailable(p) {
    if (state.data.basic && p === 3)
      return "Requires two laps with distance data";
    return "";
  }
  function go(p) {
    if (unavailable(p)) return;
    desk.halt();
    if (p === 0) {
      remember();
      state.home();
      return;
    }
    if (p === 5 || p === 6) {
      leave(p === 5 ? "scale" : "select");
      return;
    }
    if (p !== 1 && p !== 3 && !(state.data.basic && p === 2)) return;
    if (!state.data.basic && p === 3 && !state.selection.length) {
      const j = desk.lapIndexAt(state.activeCar);
      state.selection = [
        {
          car: state.activeCar,
          lap: j < 0 ? desk.fastestIndex(state.activeCar) : j,
        },
      ];
      state.q =
        j < 0
          ? 0
          : desk.byTime(
              state.frame / state.data.fps - desk.selectedLap(0).start,
            );
    }
    if (state.page === 3 && p === 1 && state.selection.length) {
      state.frame = desk.vf(0);
      state.activeCar = state.selection[0].car;
    }
    state.page = p;
    desk.render();
  }
  function toggleLap(car, lap) {
    if (!state.selection.length) state.q = 0;
    if (state.page === 3 && state.selection.length === 1) {
      state.frame = desk.vf(0);
      state.activeCar = state.selection[0].car;
    }
    state.selection = selection.toggle(state.selection, {
      car,
      lap,
    });
    if (!state.selection.length) state.page = 1;
    desk.render();
  }
  function focusLap(car, lap) {
    state.selection = selection.promote(state.selection, { car, lap }, 0);
    desk.render();
  }
  function chooseRef(index) {
    state.selection = selection.promote(
      state.selection,
      state.selection[index],
      1,
    );
    desk.render();
  }
  function singleLap(car, lap, current = false) {
    const preserve = state.page === 3 && current;
    state.selection = [{ car, lap }];
    if (!preserve)
      state.q = current
        ? desk.byTime(state.frame / state.data.fps - desk.selectedLap(0).start)
        : 0;
    go(3);
  }
  function quickCompare() {
    state.selection = selection.fastest(state.data.cars);
    state.q = 0;
    go(3);
  }
  function channel(key) {
    const active = selectedChannels();
    if (state.channels.includes(key)) {
      if (active.length <= 1) return;
      state.channels = state.channels.filter((k) => k !== key);
    } else state.channels = [...state.channels, key];
    desk.render();
  }
  function selectedChannels() {
    const keys = state.channels.filter(
      (k) => k !== 0 || state.selection.length > 1,
    );
    if (!keys.length) {
      state.channels = [4, ...state.channels];
      return [4];
    }
    return keys;
  }
  const carSelect = () =>
    '<select aria-label="Active car" data-action="selectCar">' +
    state.data.cars
      .map(
        (r, i) =>
          "<option " +
          (state.activeCar === i ? "selected" : "") +
          ' value="' +
          i +
          '">' +
          r.name +
          "</option>",
      )
      .join("") +
    "</select>";
  function mount({
    data,
    library,
    choose: open,
    exit: close,
    display,
    onActivities,
    onRunData,
  }) {
    desk.commands = {
      runData() {
        desk.halt();
        onRunData();
      },
      go,
      openRow,
      leave,
      selectCar,
      toggleLap,
      focusLap,
      singleLap,
      quickCompare,
      channel,
      step: desk.step,
      clear() {
        state.selection = [];
        desk.render();
      },
      sort() {
        state.sorted = !state.sorted;
        desk.render();
      },
      toggleSummary() {
        state.summaryOpen = !state.summaryOpen;
        desk.render();
      },
      setLayer(index) {
        state.trackLayer = index;
        desk.render();
      },
      toggleSync() {
        state.distanceSync = !state.distanceSync;
        desk.render();
      },
      toggleFollow() {
        state.follow = !state.follow;
        desk.render();
      },
      toggleBoxes() {
        state.boxes = !state.boxes;
        desk.render();
      },
      zoom(id) {
        const target = $(id).parentElement;
        if (env.document.fullscreenElement) env.document.exitFullscreen();
        else target.requestFullscreen?.().catch(() => {});
      },
      jumpToLap: desk.jumpToLap,
      chooseRef,
      inspect: desk.inspect,
      part: desk.part,
      turn: desk.turn,
      setUnits,
      play: desk.play,
      seek: desk.seek,
      changeRate(next) {
        desk.halt();
        state.rate = next;
      },
      changeLanguage() {
        state.settings.toggleLanguage();
        desk.paint();
      },
    };
    state.settings = display;
    state.unit = display.unit;
    state.data = {
      ...data,
      cars: data.cars.map((c) => ({
        ...c,
        name: esc(c.name),
        rawName: c.name,
      })),
    };
    state.runSources = library;
    state.choose = open;
    state.exit = close;
    state.home = onActivities;
    state.page = 1;
    if (state.data.basic) {
      state.frame = state.data.first;
      if (state.data.image) desk.image.src = state.data.image;
      desk.render();
      return;
    }
    const prior = state.settings.bookmark;
    if (prior) {
      state.selection = prior.selection;
      state.q = prior.position;
      state.activeCar = state.selection[0].car;
    }
    state.frame =
      prior?.frame ??
      clamp(
        Math.ceil(
          desk.lapsFor(state.activeCar)[desk.fastestIndex(state.activeCar)]
            .start * state.data.fps,
        ),
        state.data.first,
        state.data.last,
      );
    desk.image.src = state.data.image;
    desk.render();
  }
  function selectCar(i) {
    state.activeCar = i;
    desk.render();
  }
  function runOptions() {
    return state.runSources
      .map(
        (v, i) =>
          '<option translate="no" value="' +
          i +
          '" ' +
          (v.id === state.data.key ? "selected" : "") +
          ">" +
          esc(v.name) +
          "</option>",
      )
      .join("");
  }
  function update(library, unit) {
    const changed = state.runSources !== library;
    state.runSources = library;
    if (state.unit !== unit) {
      state.unit = unit;
      desk.render();
    } else if (changed) {
      const selector = root.querySelector("#ctx > select");
      if (selector) selector.innerHTML = runOptions();
    }
  }
  function context(s, tools = "") {
    const selector =
      '<select aria-label="Run" style="max-width:24vw" data-action="openRow">' +
      runOptions() +
      "</select>";
    $("ctx").innerHTML =
      selector +
      '<div class="vline"></div>' +
      small(s) +
      '<div class="tools">' +
      switcher(["km/h", "mph"], "setUnits", +(state.unit === "mph")) +
      tools +
      "</div>";
  }
  function main(x, y, html) {
    $("main").style.gridTemplateColumns = x;
    $("main").style.gridTemplateRows = y;
    $("main").innerHTML = html;
  }

  return {
    speedLegend,
    esc,
    openRow,
    $,
    G,
    W,
    A,
    cols,
    tone,
    co,
    updateColors,
    unavailable,
    go,
    selectedChannels,
    carSelect,
    context,
    main,
    mount,
    update,
  };
}
