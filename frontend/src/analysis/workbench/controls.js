let d, libraryRows, choose, exit, settings, unit, archived;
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
function openRow(i) {
  const item = libraryRows[i];
  if (item.id === d.key) go(1);
  else {
    halt();
    // Keep the displayed selection consistent if loading fails or is cancelled.
    const select = document.querySelector("#ctx > select");
    if (select)
      select.value = String(libraryRows.findIndex((r) => r.id === d.key));
    choose(item.id);
  }
}
function leave(mode) {
  halt();
  exit(mode, !d.basic && (page === 3 || page === 4) ? loc(0) : frame);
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
const pages = [
  "Sessions",
  "Report",
  "Track Metric",
  "Lap Analysis",
  "Telemetry",
  "Track setup",
  "Tracking",
];
let page = 1,
  a = 0,
  b = 1,
  la = 0,
  lb = 1,
  frame = 0,
  q = 100,
  playing = false,
  rate = 0.5,
  token = 0,
  stamp,
  activePart = 3;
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
  race = (i) => (i === 0 ? laps(a)[la] : laps(b)[lb]),
  car = (i) => c(i ? b : a),
  who = (i) => car(i).name + " L" + race(i).n,
  co = (i) => (i ? (a === b ? A : cols[b]) : cols[a]),
  curr = (i, f = frame) => c(i).samples[clamp(f, 0, d.frames - 1)],
  at = (i, f) =>
    laps(i).findIndex((l) => f / d.fps >= l.start && f / d.fps < l.end);
const elapsed = (i, x) => settings.alignment.elapsedAt(race(i), x);
const loc = (i, x = q) => fl(race(i).start + elapsed(i, x)),
  diff = (x) => elapsed(0, x) - elapsed(1, x);
const byTime = (t) => settings.alignment.positionAt(race(0), t);
function unavailable(p) {
  if (!d.basic) return "";
  if (p === 3) return "Requires two laps with distance data";
  if (p === 4 && !d.hasSpeed) return "Requires speed data";
  return "";
}
function go(p) {
  if (unavailable(p)) return;
  if (archived && p === 0) {
    leave("review");
    return;
  }
  if (p === 5 || p === 6) {
    leave(p === 5 ? "scale" : "select");
    return;
  }

  halt();
  if (d.basic) {
    page = p;
    render();
    return;
  }
  if (page === 2 && (p === 3 || p === 4)) {
    let k = at(a, frame);
    if (k >= 0) {
      la = k;
      ensurePair();
      q = byTime(frame / d.fps - race(0).start);
      activePart = sec(q) - 1;
    } else {
      la = fst(a);
      ensurePair();
      q = 0;
      activePart = 0;
    }
  }
  if ((page === 3 || page === 4) && p === 2) frame = loc(0);
  page = p;
  render();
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
  onSessions: show,
  onActivities: showActivities,
  archived: saved = false,
  showLibrary = false,
}) => {
  // Inline controls call a single public interface. Keep playback state private.
  window.desk = {
    go,
    openRow(index) {
      if (index === -1) {
        halt();
        $("ctx").querySelector("select").value = String(
          libraryRows.findIndex((v) => v.id === d.key),
        );
        showActivities();
      } else openRow(index);
    },
    leave,
    selectCar,
    chooseLap,
    jumpToLap,
    chooseRef,
    inspect,
    part,
    turn,
    setUnits,
    play,
    seek,
    choose: open,
    sessions() {
      halt();
      show();
    },
    changeRate(next) {
      halt();
      rate = next;
    },
    changeLanguage() {
      settings.toggleLanguage();
      paint();
    },
  };
  archived = saved;
  settings = display;
  unit = display.unit;
  d = {
    ...data,
    title: esc(data.title),
    cars: data.cars.map((c) => ({ ...c, name: esc(c.name), rawName: c.name })),
  };
  libraryRows = library;
  choose = open;
  exit = close;
  page = showLibrary || (!archived && !d.cars.length) ? 0 : 1;
  if (d.basic) {
    frame = d.first;
    finish = d.finish;
    if (d.image) image.src = d.image;
    render();
    return;
  }
  b = d.cars.length > 1 ? 1 : 0;
  la = fst(0);
  lb = b
    ? fst(b)
    : laps(0).reduce(
        (best, l, j) => (j !== la && l.total < laps(0)[best].total ? j : best),
        la === 0 ? 1 : 0,
      );
  q = 100;
  frame = loc(0, q);
  finish = d.finish;
  image.src = d.image;

  render();
};
function ensurePair() {
  if (a !== b || la !== lb) return;
  if (laps(a).length > 1) lb = la === 0 ? 1 : 0;
  else {
    b = (a + 1) % d.cars.length;
    lb = fst(b);
  }
}
function selectCar(i) {
  if (d.basic) {
    a = i;
    render();
    return;
  }
  halt();
  if (i === b && a !== i) {
    b = a;
    lb = la;
  }
  a = i;
  la = fst(i);
  ensurePair();
  render();
}
function chooseLap(i, j, where = page) {
  halt();
  if (i === b && a !== i) {
    b = a;
    lb = la;
  }
  a = i;
  la = j;
  ensurePair();
  frame = loc(0, 0);
  q = 0;
  activePart = 0;
  go(where);
}
function context(s, tools = "") {
  const selector = archived
    ? '<strong translate="no" style="max-width:22vw;text-overflow:ellipsis;overflow:hidden">' +
      d.title +
      "</strong>" +
      small("Read only")
    : '<select aria-label="Session" style="max-width:24vw" onchange="desk.openRow(+this.value)">' +
      libraryRows
        .map(
          (v, i) =>
            '<option value="' +
            i +
            '" ' +
            (v.id === d.key ? "selected" : "") +
            ">" +
            esc(v.name.replace(/^[a-f0-9]{8}_/i, "")) +
            "</option>",
        )
        .join("") +
      '<option value="-1">Sessions and runs</option></select>';
  $("ctx").innerHTML =
    (page ? selector : "<strong>Session library</strong>") +
    '<div class="vline"></div>' +
    small(s) +
    '<div class="tools">' +
    (page ? switcher(["km/h", "mph"], "setUnits", +(unit === "mph")) : "") +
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
    for (const id of i
      ? ["focusB"]
      : ["cam", "focusA", ...d.cars.map((_, j) => "focus" + j)])
      if ($(id)) {
        const [ctx, w, h] = setup($(id));
        text(ctx, "Preview unavailable", w / 2, h / 2, W, 14, "center");
      }
  };
  v.onloadeddata = () => {
    sync(i);
    paint();
  };
  v.onseeked = () => {
    sync(i);
    paintVideo();
  };
  document.body.appendChild(v);
  return v;
});
const vf = (i) => (!d.basic && (page === 3 || page === 4) ? loc(i) : frame);
function sync(i) {
  const v = videos[i];
  if (
    (!d.basic && page === 1) ||
    !v.readyState ||
    v.seeking ||
    (i > 0 && page !== 3)
  )
    return;
  let t = clamp(vf(i) / d.fps, 0, v.duration - 0.001);
  if (Math.abs(v.currentTime - t) > 0.006) v.currentTime = t;
}
image.onload = () => paint();
