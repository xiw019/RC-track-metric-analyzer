const labels = {
  focus: "Resize car focus",
  maps: "Resize track views",
  camera: "Resize camera height",
  split: "Resize speed and acceleration maps",
};
export default function MetricDivider({ kind }: { kind: keyof typeof labels }) {
  const horizontal = kind === "camera" || kind === "split";
  function resize(el: HTMLElement, x: number, y: number) {
    const desk = el.closest<HTMLElement>(".tm-desk");
    if (!desk) return;
    const bounds = (kind === "split" ? el.parentElement! : desk).getBoundingClientRect();
    const clamp = (v: number, min: number, max: number) =>
      Math.max(min, Math.min(v, max));
    if (kind === "focus")
      desk.style.setProperty(
        "--tm-focus",
        clamp(x - bounds.left - 6, 126, el.parentElement!.clientWidth - 380) +
          "px",
      );
    if (kind === "maps")
      desk.style.setProperty(
        "--tm-maps",
        (100 * clamp(bounds.right - x - 6, 280, bounds.width - 545)) /
          bounds.width +
          "%",
      );
    if (kind === "camera")
      desk.style.setProperty(
        "--tm-row",
        clamp(y - bounds.top - 6, 330, innerHeight * 1.15) + "px",
      );
    if (kind === "split")
      desk.style.setProperty(
        "--tm-split",
        (100 * clamp(y - bounds.top - 6, 152, bounds.height - 164)) /
          bounds.height +
          "%",
      );
  }
  return (
    <button
      type="button"
      className={"tm-handle tm-" + kind + "-handle"}
      title={labels[kind]}
      aria-label={labels[kind]}
      onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId))
          resize(e.currentTarget, e.clientX, e.clientY);
      }}
      onKeyDown={(e) => {
        if (
          !(
            horizontal ? ["ArrowUp", "ArrowDown"] : ["ArrowLeft", "ArrowRight"]
          ).includes(e.key)
        )
          return;
        e.preventDefault();
        e.stopPropagation();
        const r = e.currentTarget.getBoundingClientRect(),
          delta = ["ArrowDown", "ArrowRight"].includes(e.key) ? 18 : -18;
        resize(
          e.currentTarget,
          r.x + r.width / 2 + delta,
          r.y + r.height / 2 + delta,
        );
      }}
    />
  );
}
