import { useState } from "react";
import { clamp } from "./clamp";
import type { Video } from "../types";

// The setup canvas owns one playhead. The analysis desk keeps its own.
export function useRecordingPlayback(video: Video, initialFrame: () => number) {
  const [frame, setFrame] = useState(initialFrame);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(0.5);
  function seek(n: number) {
    setPlaying(false);
    setFrame(clamp(n, 0, video.frames - 1));
  }
  return { frame, setFrame, playing, setPlaying, rate, setRate, seek };
}

export type RecordingPlayback = ReturnType<typeof useRecordingPlayback>;
