import { useEffect, useRef, useState, type CSSProperties, type HTMLAttributes, type MouseEvent } from "react";
import { LoaderCircle } from "lucide-react";
import type { Point, Video } from "../types";
import { mapPoint } from "./finishLine";
import "./reference-frame.css";

type Mark = readonly [number, number, ...unknown[]];
type Picture = { src: string; width: number; height: number };
const frameText = {
  alt: "Calibration reference frame",
  loading: "Loading reference frame…",
  failed: "Reference frame unavailable. Close and reopen to retry.",
};

export const videoFrame = (video: Video, frame: number): Picture => ({
  src: "/api/videos/" + video.id + "/frames/" + frame,
  width: video.width,
  height: video.height,
});

// One zoomable picture whose marks and pointer positions use image pixels.
export function useReferenceFrame({ src, width, height }: Picture, selected?: Mark) {
  const [image, setImage] = useState<{ src: string; ready: boolean }>();
  const [zoom, setZoom] = useState(1);
  const plane = useRef<HTMLDivElement>(null);
  const ready = image?.src === src && image.ready;

  function center(point?: Mark) {
    const frame = plane.current;
    const view = frame?.parentElement;
    if (!frame || !view || !point) return;
    const [x, y] = point;
    view.scrollTo(
      frame.offsetLeft + (x / width) * frame.clientWidth - view.clientWidth / 2,
      frame.offsetTop + (y / height) * frame.clientHeight - view.clientHeight / 2,
    );
  }
  // Dragging a mark or receiving a new fit must not move the viewport.
  useEffect(() => {
    if (ready) center(selected);
  }, [zoom, ready]);

  return {
    src, plane, ready, center, zoom, setZoom,
    ratio: width / height,
    failed: image?.src === src && !image.ready,
    loaded: (ready: boolean) => setImage({ src, ready }),
    locate: (event: MouseEvent): Point =>
      mapPoint({ width, height }, event.currentTarget.getBoundingClientRect(), event.clientX, event.clientY),
    at: ([x, y]: Mark) => ({ left: (100 * x) / width + "%", top: (100 * y) / height + "%" }),
  };
}

export function ReferenceFrame({ view, text = frameText, children, ...surface }: {
  view: ReturnType<typeof useReferenceFrame>;
  text?: typeof frameText;
} & HTMLAttributes<HTMLDivElement>) {
  const { src, plane, ratio, zoom, ready, failed, loaded } = view;
  const dimensions = { "--frame-ratio": ratio, "--frame-zoom": zoom } as CSSProperties;
  return (
    <div className="cal-viewport" style={dimensions}>
      <div ref={plane} className="cal-plane" {...surface}>
        <img key={src} src={src} draggable={false} alt={text.alt}
          onLoad={() => loaded(true)} onError={() => loaded(false)} />
        {ready ? children : (
          <div className="cal-loading">
            {failed ? text.failed : <><LoaderCircle size={17} className="spin" /> {text.loading}</>}
          </div>
        )}
      </div>
    </div>
  );
}
