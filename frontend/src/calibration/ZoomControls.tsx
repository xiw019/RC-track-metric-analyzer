import { ZoomIn, ZoomOut } from "lucide-react";
type Props = {
  zoom: number;
  setZoom: (n: number) => void;
  fitLabel?: string;
  title?: string;
};
export default function ZoomControls({
  zoom,
  setZoom,
  fitLabel,
  title,
}: Props) {
  return (
    <>
      <button
        type="button"
        aria-label="Zoom out"
        disabled={zoom === 1}
        onClick={() => setZoom(zoom / 2)}
      >
        <ZoomOut size={16} />
      </button>
      {fitLabel ? (
        <button
          type="button"
          title={title}
          aria-label={fitLabel}
          onClick={() => setZoom(1)}
        >
          {zoom}×
        </button>
      ) : (
        <small>{zoom}×</small>
      )}
      <button
        type="button"
        aria-label="Zoom in"
        disabled={zoom === 4}
        onClick={() => setZoom(zoom * 2)}
      >
        <ZoomIn size={16} />
      </button>
    </>
  );
}
