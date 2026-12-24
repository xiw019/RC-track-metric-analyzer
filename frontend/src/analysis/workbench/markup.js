// Actions carry typed arguments as data. The delegated listener accepts only
// commands declared by this desk, even when a click bubbles through a table row.
export function action(command) {
  if (typeof command === "string") return 'data-action="' + command + '"';
  const [name, ...args] = command;
  return (
    'data-action="' +
    name +
    "\" data-args='" +
    JSON.stringify(args).replaceAll("'", "&#39;") +
    "'"
  );
}
const small = (t) => "<small>" + t + "</small>",
  chip = (color) => '<span class="chip" style="--c:' + color + '"></span>',
  btn = (label, command, k = "flat") =>
    '<button class="' + k + '" ' + action(command) + ">" + label + "</button>",
  block = (body) => '<div class="stack">' + body + "</div>",
  head = (label, sub = "") =>
    '<div class="head"><span>' + label + "</span>" + small(sub) + "</div>",
  canvas = (id, cls = "") =>
    '<figure><canvas id="' + id + '" class="' + cls + '"></canvas></figure>',
  band = (list) =>
    '<div class="pace">' +
    list
      .map(
        ([l, v, u = "", t = "var(--text)", id = ""]) =>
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
function row(fields, event, sel = false, col = "var(--text)", id = "") {
  return (
    '<tr id="' +
    id +
    '" class="' +
    (event ? "selectable " : "") +
    (sel ? "sel" : "") +
    '" style="--c:' +
    col +
    '" ' +
    (event ? action(event) : "") +
    ">" +
    fields.map((v) => "<td>" + v + "</td>").join("") +
    "</tr>"
  );
}
const switcher = (labels, cb, active) =>
  '<div class="switch">' +
  labels.map((t, j) => btn(t, [cb, j], active === j ? "on" : "")).join("") +
  "</div>";
const add = (s, cl = "note") => '<div class="' + cl + '">' + s + "</div>";
export {
  small,
  chip,
  btn,
  block,
  head,
  canvas,
  band,
  split,
  tab,
  row,
  switcher,
  add,
};
