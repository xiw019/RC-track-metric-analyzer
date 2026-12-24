import { useEffect, useRef, useState, type CSSProperties, type MouseEventHandler, type ReactNode } from "react";
import { LoaderCircle } from "lucide-react";
import type { Video } from "../types";
import "./reference-frame.css";

type Mark = readonly [number, number, ...unknown[]];

export function useReferenceFrame(video: Video, frameNumber: number, selected?: Mark) {
  const src = "/api/videos/" + video.id + "/frames/" + frameNumber;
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
      frame.offsetLeft + (x / video.width) * frame.clientWidth - view.clientWidth / 2,
      frame.offsetTop + (y / video.height) * frame.clientHeight - view.clientHeight / 2,
    );
  }
  // Dragging a mark or receiving a new fit must not move the viewport.
  useEffect(() => {
    if (ready) center(selected);
  }, [zoom, ready]);

  return {
    src, plane, ready, center, zoom, setZoom,
    ratio: video.width / video.height,
    failed: image?.src === src && !image.ready,
    loaded: (ready: boolean) => setImage({ src, ready }),
  };
}

export function ReferenceFrame({ view, children, onClick }: {
  view: ReturnType<typeof useReferenceFrame>;
  children: ReactNode;
  onClick?: MouseEventHandler<HTMLDivElement>;
}) {
  const { src, plane, ratio, zoom, ready, failed, loaded } = view;
  const dimensions = { "--frame-ratio": ratio, "--frame-zoom": zoom } as CSSProperties;
  return (
    <div className="cal-viewport" style={dimensions}>
      <div ref={plane} className="cal-plane" onClick={onClick}>
        <img key={src} src={src} draggable={false} alt="Calibration reference frame"
          onLoad={() => loaded(true)} onError={() => loaded(false)} />
        {ready ? children : (
          <div className="cal-loading">
            {failed ? "Reference frame unavailable. Close and reopen to retry." : (
              <><LoaderCircle size={17} className="spin" /> Loading reference frame…</>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
