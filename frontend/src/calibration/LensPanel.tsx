import { useEffect, useState } from "react";
import {
  Aperture,
  Check,
  ChevronDown,
  Download,
  LoaderCircle,
  RotateCcw,
} from "lucide-react";
import VideoPicker from "../library/VideoPicker";
import { api } from "../api";
import type { Video } from "../types";
import "./lens.css";

type Props = {
  video: Video;
  task: (fn: () => Promise<void>) => Promise<void>;
  reload: () => Promise<void>;
};

export default function LensPanel({ video, task, reload }: Props) {
  const [lens, setLens] = useState(video.lens);
  const [pending, setPending] = useState("");
  useEffect(() => {
    setLens(video.lens);
  }, [video.id, video.lens]);

  async function update(file: File | null) {
    if (pending) return;
    if (
      lens &&
      !window.confirm(
        file
          ? "Replace this video's lens settings if the new calibration succeeds?"
          : "Remove lens correction and recalculate this video's results?",
      )
    )
      return;
    setPending(file ? "Calibrating…" : "Removing…");
    try {
      await task(async () => {
        const path = "/videos/" + video.id + "/lens";
        if (file) {
          const data = new FormData();
          data.append("file", file);
          setLens(
            await api<Video["lens"]>(path, { method: "POST", body: data }),
          );
        } else {
          await api<null>(path, { method: "DELETE" });
          setLens(null);
        }
        setPending("Updating…");
        await reload();
      });
    } finally {
      setPending("");
    }
  }

  return (
    <details className="lens-panel" aria-busy={!!pending}>
      <summary>
        <Aperture size={16} />
        Lens correction
        <span role="status" className={lens ? "is-applied" : ""}>
          {pending ? (
            <>
              <LoaderCircle size={13} className="spin" />
              {pending}
            </>
          ) : lens ? (
            <>
              <Check size={13} />
              Applied
            </>
          ) : (
            "Optional"
          )}
        </span>
        <ChevronDown className="lens-chevron" size={15} />
      </summary>
      <div className="lens-body">
        {lens && (
          <div className="lens-metrics">
            <span>
              Frames used <b>{lens.views}</b>
            </span>
            <span title="Root mean square reprojection error">
              RMS error <b>{lens.rms.toFixed(2)}</b> px
            </span>
          </div>
        )}
        <a href="/calibration-board.svg" download="calibration-board.svg">
          <Download size={14} />
          Download board <small>A4 landscape · 10 × 7</small>
        </a>
        <p>
          Print the checkerboard at actual size and mount it flat. Record for
          10–25 seconds. Move it from the center to all four corners, tilting it
          slightly. Keep the whole board in focus and in frame.
        </p>
        <p>
          Match the original lens, zoom, and stabilization settings. Record at{" "}
          {video.width} × {video.height} and {+video.fps.toFixed(2)} fps.
        </p>
        <div className="lens-actions">
          <VideoPicker
            disabled={!!pending}
            title="MP4, MOV, AVI, MKV, or WebM up to 512 MB"
            onPick={update}
            size={15}
          >
            {lens ? "Replace clip" : "Upload calibration clip"}
          </VideoPicker>
          {lens && (
            <button
              type="button"
              disabled={!!pending}
              aria-label="Remove lens correction"
              onClick={() => void update(null)}
            >
              <RotateCcw size={14} />
              Remove
            </button>
          )}
        </div>
        <small>
          Correction applies only to this video's analysis. The original file
          stays unchanged.
        </small>
      </div>
    </details>
  );
}
