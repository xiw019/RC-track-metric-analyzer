import { useLayoutEffect, useRef, useState } from "react";
import { tr } from "../locale/Language";
import { colors, type Box } from "./cameraState";

type FrameBox = [id: number, observed: boolean, ...bounds: Box];
function drawBoxes(ctx: CanvasRenderingContext2D, boxes: FrameBox[]) {
  if (!boxes.length) return;
  ctx.save();
  ctx.lineWidth = 2;
  ctx.font = "bold 17px sans-serif";
  boxes.forEach(([id, observed, x, y, w, h], i) => {
    ctx.strokeStyle = ctx.fillStyle = colors[i % colors.length];
    ctx.setLineDash(observed ? [] : [4, 4]);
    ctx.strokeRect(x - 4, y - 4, w + 8, h + 8);
    ctx.fillText(tr("Car") + " " + id, x, Math.max(18, y - 10));
  });
  ctx.restore();
}

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export function useCameraPreview(enabled: boolean, captureId?: string, previewId?: string) {
  const [drawn, setDrawn] = useState<string>();
  const picture = useRef<HTMLCanvasElement>(null);
  const preview = useRef<AbortController | null>(null);
  const shown = useRef({ connection: 0, frame: -1 });

  useLayoutEffect(() => {
    shown.current = { connection: 0, frame: -1 };
    setDrawn(undefined);
  }, [captureId, previewId]);

  useLayoutEffect(() => {
    if (!enabled || !captureId) return;
    const controller = new AbortController();
    const { signal } = controller;
    preview.current = controller;

    let matched = false;
    async function draw(reply: Response) {
      // Status and JPEG requests can see opposite sides of a reconnect.
      if (
        reply.headers.get("X-RC-Capture") !== captureId ||
        (previewId && reply.headers.get("X-Preview-Id") !== previewId)
      ) {
        matched = false;
        setDrawn(undefined);
        await reply.body?.cancel();
        return wait(200);
      }
      // Drawing on canvas keeps the last frame visible while WebKit decodes the next.
      const bitmap = await createImageBitmap(await reply.blob());
      try {
        const canvas = picture.current;
        if (signal.aborted || !canvas) return;
        const ctx = canvas.getContext("2d")!;
        ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        if (!matched) {
          matched = true;
          setDrawn(captureId);
        }
        const boxes = reply.headers.get("X-Timed-Cars");
        if (boxes) drawBoxes(ctx, JSON.parse(boxes));
        shown.current = {
          connection: Number(reply.headers.get("X-Connection")),
          frame: Number(reply.headers.get("X-Frame")),
        };
      } finally {
        bitmap.close();
      }
    }

    async function stream() {
      // One outstanding frame at a time. A slow window skips frames without building a queue.
      while (!signal.aborted) {
        const { connection, frame } = shown.current;
        try {
          const reply = await fetch(
            `/api/live/frame?connection=${connection}&after=${frame}`,
            { signal },
          );
          if (signal.aborted) return;
          if (reply.status === 200) await draw(reply);
          else await wait(200);
        } catch {
          if (!signal.aborted) await wait(300);
        }
      }
    }
    void stream();
    return () => {
      controller.abort();
      preview.current = null;
    };
  }, [enabled, captureId, previewId]);
  return {
    picture,
    shown,
    ready: !!captureId && drawn === captureId,
    pause: () => {
      preview.current?.abort();
      if (previewId) setDrawn(undefined);
    },
  };
}
