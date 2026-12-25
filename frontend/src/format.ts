export const num = (v: number | null | undefined, precision = 3) =>
  v != null && Number.isFinite(v) ? v.toFixed(precision) : "—";
export const sg = (v: number) => (v < 0 ? "−" : "+") + num(Math.abs(v));
