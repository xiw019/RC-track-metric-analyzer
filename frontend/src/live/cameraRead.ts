import { api } from "../api";

/** Retry reads only. The next request starts after the preceding one finishes. */
export function cameraRead<T>(
  path: "/live" | "/live/devices",
  receive: (data: T) => boolean | void,
  retrying: () => void,
) {
  let closed = false;
  let timer: number | undefined;
  let current: AbortController | undefined;
  let delay = 500;
  async function read() {
    const controller = new AbortController();
    current = controller;
    const timeout = window.setTimeout(
      () => controller.abort(),
      path === "/live" ? 4000 : 12000,
    );
    let data: T;
    try {
      data = await api<T>(path, {
        signal: controller.signal,
        cache: "no-store",
      });
    } catch {
      if (!closed) {
        retrying();
        timer = window.setTimeout(read, delay);
        delay = Math.min(5000, delay * 2);
      }
      return;
    } finally {
      window.clearTimeout(timeout);
    }
    if (closed) return;
    delay = 500;
    if (receive(data)) timer = window.setTimeout(read, 200);
  }
  void read();
  return () => {
    closed = true;
    window.clearTimeout(timer);
    current?.abort();
  };
}
