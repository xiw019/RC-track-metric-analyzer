let d, runSources, choose, exit, settings, unit, home;
function setUnits(index) {
  unit = index ? "mph" : "km/h";
  settings.setUnit(unit);
  render();
}
function speed(v) {
  return !Number.isFinite(v) ? null : unit === "mph" ? v / 1.609344 : v;
}
function speedLegend() {
  return (
    settings
      .speedTicks(d.ceiling, unit)
      .map((value, i) => chip(settings.speedStops[i]) + value)
      .join("") +
    " " +
    unit
  );
}
function esc(value) {
  const span = document.createElement("span");
  span.textContent = value;
  return span.innerHTML;
}
function remember() {
  if (!d.basic)
    settings.remember?.({
      selection,
      position: q,
      frame: page === 3 ? vf(0) : frame,
    });
}
function openRow(i) {
  const item = runSources[i];
  if (item.id === d.key) go(1);
  else {
    halt();
    // Keep the displayed selection consistent if loading fails or is cancelled.
    const select = document.querySelector("#ctx > select");
    if (select)
      select.value = String(runSources.findIndex((r) => r.id === d.key));
    remember();
    choose(item.id);
  }
}
function leave(mode) {
  halt();
  remember();
  exit(mode, page === 3 ? vf(0) : frame);
}
const $ = (x) => document.getElementById(x),
  themeColor = (name) =>
    getComputedStyle(document.documentElement)
      .getPropertyValue("--" + name)
      .trim(),
  G = themeColor("positive"),
  R = themeColor("negative"),
  W = themeColor("text"),
  A = themeColor("amber"),
  cols = [G, R, "#e59ed5", "#d6c5ff", "#ffce81", "#8ce2ea"];
let selection = [],
  distanceSync = true,
  follow = true,
  boxes = true,
  trackLayer = 0,
  channels = [4, 0],
  sorted = false,
  // The overview summary shows the fastest car until expanded to every car.
  summaryOpen = false;
let page = 1,
  a = 0,
  frame = 0,
  q = 0,
  playing = false,
  rate = 0.5,
  token = 0,
  stamp;
const image = new Image();
let finish = [];
const clamp = (n, l = 0, h = 200) => Math.min(h, Math.max(l, n)),
  sec = (x) => Math.min(3, 1 + Math.floor((x * 3) / 200)),
  num = (v, k = 3) => (Number.isFinite(v) ? v.toFixed(k) : "—"),
  sg = (v) => (v < 0 ? "−" : "+") + num(Math.abs(v)),
  tone = (v) => (v > 0 ? R : v < 0 ? G : W),
  fl = (t) => Math.round(d.fps * t),
  time = (f) => num(f / d.fps);
const c = (i) => d.cars[i],
  laps = (i) => c(i).laps,
  fst = (i) =>
    laps(i).reduce((x, l, j) => (l.total < laps(i)[x].total ? j : x), 0),
  // The fastest lap with distance data, or -1. Only these can be compared.
  fstTraced = (i) =>
    laps(i).reduce(
      (x, l, j) =>
        l.traced && (x < 0 || l.total < laps(i)[x].total) ? j : x,
      -1,
    ),
  comparable = () => allLaps().filter((l) => l.traced).length,
  race = (i) => laps(selection[i].car)[selection[i].lap],
  car = (i) => c(selection[i].car),
  who = (i) => car(i).name + " L" + race(i).n,
  co = (i) => colors[i],
  curr = (i, f = frame) => c(i).samples[clamp(f, 0, d.frames - 1)],
  at = (i, f = frame) =>
    laps(i).findIndex((l) => f / d.fps >= l.start && f / d.fps < l.end);
const elapsed = (i, x) => settings.alignment.elapsedAt(race(i), x);
const loc = (i, x = q) => fl(race(i).start + elapsed(i, x)),
  diff = (x) => elapsed(0, x) - elapsed(1, x);
const byTime = (t) => settings.alignment.positionAt(race(0), t);
let colors = [],
  paletteByLap = new Map();
function updateColors() {
  const keys = selection.map(({ car, lap }) => car + ":" + lap);
  const retained = new Map(
    keys
      .filter((key) => paletteByLap.has(key))
      .map((key) => [key, paletteByLap.get(key)]),
  );
  const assigned = new Set(retained.values());
  colors = selection.map(({ car }, i) => {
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
  if (p === 3 && (d.basic || !comparable())) return "Requires distance data";
  return "";
}
function go(p) {
  if (unavailable(p)) return;
  halt();
  if (p === 0) {
    remember();
    home();
    return;
  }
  if (p === 5 || p === 6) {
    leave(p === 5 ? "scale" : "select");
    return;
  }
  if (p !== 1 && p !== 3 && !(d.basic && p === 2)) return;
  if (!d.basic && p === 3 && !selection.length) {
    const j = at(a);
    if (laps(a)[j]?.traced) {
      selection = [{ car: a, lap: j }];
      q = byTime(frame / d.fps - race(0).start);
    } else {
      // A parked car has nothing to analyze. Open the fastest car that does.
      const car = [a, ...order()].find((i) => fstTraced(i) >= 0);
      selection = [{ car, lap: fstTraced(car) }];
      q = 0;
    }
  }
  if (page === 3 && p === 1 && selection.length) {
    frame = vf(0);
    a = selection[0].car;
  }
  page = p;
  render();
}
function toggleLap(car, lap) {
  if (!selection.length) q = 0;
  if (page === 3 && selection.length === 1) {
    frame = vf(0);
    a = selection[0].car;
  }
  selection = settings.selection.toggle(selection, { car, lap });
  if (!selection.length) page = 1;
  render();
}
function focusLap(car, lap) {
  selection = settings.selection.promote(selection, { car, lap }, 0);
  render();
}
function chooseRef(index) {
  selection = settings.selection.promote(selection, selection[index], 1);
  render();
}
function singleLap(car, lap, current = false) {
  const preserve = page === 3 && current;
  selection = [{ car, lap }];
  if (!preserve) q = current ? byTime(frame / d.fps - race(0).start) : 0;
  go(3);
}
function quickCompare() {
  selection = settings.selection.fastest(d.cars);
  q = 0;
  go(3);
}
function channel(key) {
  const active = selectedChannels();
  if (channels.includes(key)) {
    if (active.length <= 1) return;
    channels = channels.filter((k) => k !== key);
  } else channels = [...channels, key];
  render();
}
function selectedChannels() {
  const keys = channels.filter((k) => k !== 0 || selection.length > 1);
  if (!keys.length) {
    channels = [4, ...channels];
    return [4];
  }
  return keys;
}
const small = (t) => "<small>" + t + "</small>",
  chip = (color) => '<span class="chip" style="--c:' + color + '"></span>',
  btn = (label, event, k = "flat") =>
    '<button class="' +
    k +
    '" onclick="desk.' +
    event +
    '">' +
    label +
    "</button>",
  block = (body) => '<div class="stack">' + body + "</div>",
  head = (label, sub = "") =>
    '<div class="head"><span>' + label + "</span>" + small(sub) + "</div>",
  canvas = (id, cls = "") =>
    '<figure><canvas id="' + id + '" class="' + cls + '"></canvas></figure>',
  band = (list) =>
    '<div class="pace">' +
    list
      .map(
        ([l, v, u = "", t = W, id = ""]) =>
          "<div>" +
          small(l) +
          '<strong id="' +
          id +
          '" style="color:' +
          t +
          '">' +
          v +
          "</strong><i>" +
          u +
          "</i></div>",
      )
      .join("") +
    "</div>";
function split(x, y, list, style = "") {
  return (
    '<div class="split" style="grid-template-columns:' +
    x +
    ";grid-template-rows:" +
    y +
    ";" +
    style +
    '">' +
    list.join("") +
    "</div>"
  );
}
function tab(headers, rows, name = "") {
  return (
    '<table class="' +
    name +
    '"><thead><tr>' +
    headers.map((v) => "<th>" + v + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows.join("") +
    "</tbody></table>"
  );
}
function row(fields, event, sel = false, col = W, id = "") {
  return (
    '<tr id="' +
    id +
    '" class="' +
    (event ? "selectable " : "") +
    (sel ? "sel" : "") +
    '" style="--c:' +
    col +
    '" ' +
    (event ? 'onclick="desk.' + event + '"' : "") +
    ">" +
    fields.map((v) => "<td>" + v + "</td>").join("") +
    "</tr>"
  );
}
const switcher = (labels, cb, active) =>
  '<div class="switch">' +
  labels
    .map((t, j) => btn(t, cb + "(" + j + ")", active === j ? "on" : ""))
    .join("") +
  "</div>";
const carSelect = () =>
  '<select aria-label="Active car" onchange="desk.selectCar(+this.value)">' +
  d.cars
    .map(
      (r, i) =>
        "<option " +
        (a === i ? "selected" : "") +
        ' value="' +
        i +
        '">' +
        r.name +
        "</option>",
    )
    .join("") +
  "</select>";
window.mountDesk = ({
  data,
  library,
  choose: open,
  exit: close,
  display,
  onActivities,
}) => {
  // Inline controls call a single public interface. Keep playback state private.
  window.desk = {
    go,
    openRow,
    leave,
    selectCar,
    toggleLap,
    focusLap,
    singleLap,
    quickCompare,
    channel,
    step,
    clear() {
      selection = [];
      render();
    },
    sort() {
      sorted = !sorted;
      render();
    },
    toggleSummary() {
      summaryOpen = !summaryOpen;
      render();
    },
    setLayer(index) {
      trackLayer = index;
      render();
    },
    toggleSync() {
      distanceSync = !distanceSync;
      render();
    },
    toggleFollow() {
      follow = !follow;
      render();
    },
    toggleBoxes() {
      boxes = !boxes;
      render();
    },
    zoom(id) {
      const target = $(id).parentElement;
      if (document.fullscreenElement) document.exitFullscreen();
      else target.requestFullscreen?.().catch(() => {});
    },
    jumpToLap,
    showLap,
    chooseRef,
    inspect,
    part,
    turn,
    setUnits,
    play,
    seek,
    changeRate(next) {
      halt();
      rate = next;
    },
    changeLanguage() {
      settings.toggleLanguage();
      paint();
    },
  };
  settings = display;
  unit = display.unit;
  d = {
    ...data,
    title: esc(data.title),
    cars: data.cars.map((c) => ({ ...c, name: esc(c.name), rawName: c.name })),
  };
  runSources = library;
  choose = open;
  exit = close;
  home = onActivities;
  page = 1;
  if (d.basic) {
    frame = d.first;
    finish = d.finish;
    if (d.image) image.src = d.image;
    render();
    return;
  }
  if (!laps(a)?.length) a = order()[0];
  const prior = settings.bookmark;
  if (prior) {
    selection = prior.selection;
    q = prior.position;
    a = selection[0].car;
  }
  frame =
    prior?.frame ??
    clamp(Math.ceil(laps(a)[fst(a)].start * d.fps), d.first, d.last);
  finish = d.finish;
  image.src = d.image;
  render();
};
function selectCar(i) {
  a = i;
  render();
}
function context(s, tools = "") {
  const selector =
    '<select aria-label="Run" style="max-width:24vw" onchange="desk.openRow(+this.value)">' +
    runSources
      .map(
        (v, i) =>
          '<option translate="no" value="' +
          i +
          '" ' +
          (v.id === d.key ? "selected" : "") +
          ">" +
          esc(v.name) +
          "</option>",
      )
      .join("") +
    "</select>";
  $("ctx").innerHTML =
    selector +
    '<div class="vline"></div>' +
    small(s) +
    '<div class="tools">' +
    switcher(["km/h", "mph"], "setUnits", +(unit === "mph")) +
    tools +
    "</div>";
}
function main(x, y, html) {
  $("main").style.gridTemplateColumns = x;
  $("main").style.gridTemplateRows = y;
  $("main").innerHTML = html;
}
function foot(t) {
  $("foot").className = "small";
  $("foot").innerHTML = t;
}
function pointer(id, fn) {
  let el = $(id);
  el.onpointerdown = (e) => {
    el.setPointerCapture(e.pointerId);
    fn(e.offsetX, e.offsetY, el);
  };
  el.onpointermove = (e) => {
    if (el.hasPointerCapture(e.pointerId)) fn(e.offsetX, e.offsetY, el);
  };
}
const videos = [0, 1].map((_, i) => {
  let v = document.createElement("video");
  v.preload = "auto";
  v.muted = true;
  v.playsInline = true;
  v.onerror = () => {
    if (d) paintVideo();
  };
  v.onloadeddata = () => {
    sync(i);
    paint();
  };
  v.onseeked = () => {
    paintVideo();
    sync(i);
  };
  document.body.appendChild(v);
  return v;
});
// Charts always use distance. Only replay and the moving markers change clock.
function vf(i) {
  if (page !== 3) return frame;
  const lap = race(i);
  const t = distanceSync ? elapsed(i, q) : Math.min(lap.total, elapsed(0, q));
  return clamp(fl(lap.start + t), d.first, d.last);
}
function sync(i) {
  const v = videos[i];
  if (
    !v.readyState ||
    v.seeking ||
    (i === 1 && (page !== 3 || selection.length < 2))
  )
    return;
  const target = clamp((vf(i) + 0.25) / d.fps, 0, v.duration - 0.001);
  if (Math.abs(v.currentTime - target) > 0.45 / d.fps) v.currentTime = target;
}
image.onload = () => paint();
