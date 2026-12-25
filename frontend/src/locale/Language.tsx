import { useSyncExternalStore } from "react";
import { zh } from "./zh";
const key = "rcTrack.language";
const listeners = new Set<() => void>();
let chinese = false;
try {
  chinese = localStorage.getItem(key) === "zh-Hans";
} catch {
  /* private window */
}
function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
export function toggleLanguage() {
  chinese = !chinese;
  try {
    localStorage.setItem(key, chinese ? "zh-Hans" : "en");
  } catch {
    /* session only */
  }
  for (const fn of listeners) fn();
}
function languageLabel() {
  return chinese ? "English" : "简体中文";
}
function syncLanguageButton(node: Element) {
  const label = languageLabel();
  if (node.textContent !== label) node.textContent = label;
}
// Text inside translate="no" belongs to React, including generated car numbers.
export function useTranslation(text: string) {
  const read = () => tr(text);
  return useSyncExternalStore(subscribe, read, read);
}

export function LanguageSwitch() {
  const label = useSyncExternalStore(subscribe, languageLabel);
  return (
    <button className="language-toggle" translate="no" onClick={toggleLanguage}>
      {label}
    </button>
  );
}
const patterns: [RegExp, string][] = [
  [/^Select (\d+) seconds from the playhead, up to the end of the clip$/, "从播放头起选择 $1 秒，最多到片段末尾"],
  [/^Select (\d+) seconds from the playhead, up to the end of the video$/, "从播放头起选择 $1 秒，最多到视频末尾"],
  [/^F(\d+) · Enter minutes and seconds, seconds alone, or a frame such as F120$/, "F$1 · 输入分秒、秒数或帧号（如 F120）"],
  [/^Play F(\d+) to F(\d+)$/, "播放第 $1 帧至第 $2 帧"],
  [
    /^(\d+) tile corners matched\. Check the grid near the camera and at the far end of the track\.$/,
    "匹配了 $1 个地垫角点，请检查赛道近端和远端的网格。",
  ],
  [/^50 cm tiles, (\d+) corners matched$/, "50 cm 地垫，匹配了 $1 个角点"],
  [/^Analyzed · (.+)$/, "已分析 · $1"],
  [/^Not analyzed · (.+)$/, "未分析 · $1"],
  [/^Best lap (\d+)$/, "最快圈 L$1"],
  [/^Follow (\d+) cars?$/, "追踪 $1 台车"],
  [/^(\d+) of (\d+) selected$/, "已选 $1 / $2 台车"],
  [
    /^(\d+) corners matched\. Check the grid near the camera and at the far end\.$/,
    "匹配了 $1 个角点，请检查近端和远端网格。",
  ],
  [
    /^Recorded timing \/ (\d+) of (\d+) laps contain tracking gaps$/,
    "计时记录 / 共 $2 圈，$1 圈有追踪缺口",
  ],
  [/^Dashed lines show tracking gaps · (.+)$/, "虚线表示追踪缺口 · $1"],
  [/^Compared with best lap (\d+)$/, "对照最快圈 L$1"],
  [/^Max (km\/h|mph)$/, "极速 $1"],
  [
    /^Track (\d+) cars? from F(\d+) through F(\d+) using (.+)\? This replaces the saved tracks for this video\. The video and calibration will stay intact\.$/,
    "从 F$2 到 F$3 重新追踪 $1 台车？将替换当前录像的工作轨迹。已保存的独立场次、录像和校准不受影响。",
  ],
  [
    /^Resume from F(\d+) through F(\d+)\? This keeps earlier frames in the saved range\.$/,
    "从 F$1 继续追踪至 F$2？将保留此前的帧。",
  ],
  [/^Tracking (\d+) \/ (\d+) frames(.*)$/, "正在追踪 $1 / $2 帧$3"],
  [/^Gap scan finished\. Recovered (\d+) of (\d+) missed frames\.$/, "缺口检查完成，$2 个丢失帧中补回了 $1 个。"],
  [/^(\d+) points$/, "$1 个点"],
  [/^Redraw box for (.+)$/, "重新框选 $1"],
  [/^Rename (.+)$/, "修改车名 $1"],
  [/^Remove exclusion (\d+)$/, "移除排除区 $1"],
  [/^Stop following (.+)$/, "停止追踪 $1"],
  [/^Name of car (\d+)$/, "车名 $1"],
  [/^(\d+) laps$/, "$1 圈"],
];
export function tr(value: string): string {
  if (!chinese || !/[a-zA-Z]/.test(value)) return value;
  const original = value.trim(),
    s = original.replace(/\s+/g, " ");
  let translated = Object.hasOwn(zh, s) ? zh[s] : undefined;
  if (!translated) {
    const match = patterns.find(([regex]) => regex.test(s));
    // Keep spaces inside captured car names when the original label matches.
    if (match) translated = (original !== s && match[0].test(original) ? original : s).replace(...match);
  }
  return translated ? value.replace(original, () => translated!) : value;
}

// The editor and the analysis shadow tree both update labels during playback.
// Remember original strings per node. Never replace elements, focus, or input values.
export function attachLanguage(doc: Document | ShadowRoot, names: string[] = []) {
  const owner = "host" in doc ? doc.ownerDocument : doc;
  const host = "host" in doc ? doc.host : doc.documentElement;
  const labels = new WeakMap<Node, { source: string; rendered: string }>();
  const attrs = ["title", "aria-label", "placeholder", "alt"];
  const withLabels = attrs.map((name) => `[${name}]`).join(",");
  function update(n: Node, value: string, write: (s: string) => void) {
    const prior = labels.get(n);
    const source = prior?.rendered === value ? prior.source : value;
    if (!/[a-zA-Z]/.test(source) && !prior) return;
    const rendered = names.includes(source.trim()) ? source : tr(source);
    if (rendered !== source) labels.set(n, { source, rendered });
    else labels.delete(n);
    if (value !== rendered) write(rendered);
  }
  function translate(node: Node) {
    const parent = node.nodeType === 1 ? (node as Element) : node.parentElement;
    if (
      !parent ||
      parent.closest(
        'script,style,textarea,[translate="no"],[contenteditable="true"]',
      )
    )
      return;
    if (node.nodeType === 3) {
      if (parent.tagName === "OPTION" && !parent.hasAttribute("value")) return;
      const t = node as Text;
      if (chinese || labels.has(t)) update(t, t.data, (s) => (t.data = s));
    } else if (node.nodeType === 1) {
      for (const a of attrs) {
        const attr = parent.getAttributeNode(a);
        if (attr) update(attr, attr.value, (s) => (attr.value = s));
      }
    }
  }
  function scan(node: Node) {
    translate(node);
    if (node.nodeType !== 1) return;
    // Most nodes in a long Run are layout, numbers and whitespace. Check
    // ancestors only for possible translations or labels we need to restore.
    (node as Element).querySelectorAll(withLabels).forEach(translate);
    const tree = owner.createTreeWalker(node, NodeFilter.SHOW_TEXT);
    for (let text = tree.nextNode(); text; text = tree.nextNode()) {
      if (labels.has(text) || (chinese && /[a-zA-Z]/.test((text as Text).data)))
        translate(text);
    }
  }
  function apply() {
    host.setAttribute("lang", chinese ? "zh-Hans" : "en");
    if ("host" in doc) Array.from(doc.children).forEach(scan);
    else if (doc.body) scan(doc.body);
    doc.querySelectorAll("[data-language]").forEach(syncLanguageButton);
  }
  const observer = new MutationObserver((records) => {
    const added = new Set<Node>();
    const changed = new Set<Node>();
    function onAdd(node: Node) {
      if (node instanceof Element && node.hasAttribute("data-language")) syncLanguageButton(node);
      if (chinese) added.add(node);
    }
    for (const { type, target, addedNodes } of records) {
      if (type === "childList") {
        addedNodes.forEach(onAdd);
        continue;
      }
      if (!chinese) continue;
      // A translated text node also emits a mutation. Only process a newer edit.
      if (type === "characterData" && labels.get(target)?.rendered === (target as Text).data)
        continue;
      changed.add(target);
    }
    // One render can insert a subtree and also update its descendants.
    function covered(node: Node) {
      for (let p = node.parentNode; p; p = p.parentNode)
        if (added.has(p)) return true;
      return false;
    }
    for (const n of added) if (!covered(n)) scan(n);
    for (const n of changed) if (!added.has(n) && !covered(n)) translate(n);
  });
  observer.observe(doc, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: attrs,
  });
  const unsubscribe = subscribe(apply);
  apply();
  return () => {
    observer.disconnect();
    unsubscribe();
  };
}
