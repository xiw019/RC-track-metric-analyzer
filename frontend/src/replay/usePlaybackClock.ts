import { useCallback, useEffect, useRef } from "react";
import { clamp } from "./clamp";

export type PreviewState = "loading" | "ready" | "failed";

type Clock = {
  src: string;
  previewState: PreviewState;
  setPreviewState: (state: PreviewState) => void;
  stillReady?: boolean;
  rate: number;
  frame: number;
  playing: boolean;
  fps: number;
  playFrom: number;
  playUntil: number;
  limited: boolean;
  loop: boolean;
  setFrame: (value: number) => void;
  setPlaying: (value: boolean) => void;
  onLimit?: () => void;
};
export function usePlaybackClock({
  src,
  previewState,
  setPreviewState,
  stillReady,
  rate,
  frame,
  playing,
  fps,
  playFrom,
  playUntil,
  limited,
  loop,
  setFrame,
  setPlaying,
  onLimit,
}: Clock) {
  const el = useRef<HTMLVideoElement>(null);
  const attach = useCallback((video: HTMLVideoElement) => {
    el.current = video;
    video.src = src;
    return () => {
      // Also release paused videos and unfinished range requests on navigation.
      el.current = null;
      video.removeAttribute("src");
      video.load();
    };
  }, [src]);
  const preview = previewState === "ready";
  useEffect(() => {
    const video = el.current;
    if (preview && video && video.playbackRate !== rate)
      video.playbackRate = rate;
  }, [preview, rate]);
  useEffect(() => {
    const video = el.current;
    if (!video || !preview) return;
    // Choosing an already playing lap again sets only the playhead. Keep
    // that restart distinct from ordinary frame notifications during play.
    const restarting = limited && frame === playFrom;
    if (!playing || restarting) {
      if (!playing && !video.paused) video.pause();
      const time = (frame + 0.2) / fps;
      if (Math.abs(video.currentTime - time) > (playing ? 1 : 0.13) / fps)
        video.currentTime = time;
    }
  }, [frame, playing, preview, fps, playFrom, limited]);
  useEffect(() => {
    const video = el.current;
    if (!video || !preview || !playing) return;
    let stopped = false,
      handle = 0;
    // Seek on a new play interval as the parent can change both lap and play
    // state in one render. Do not seek on every reported playback frame.
    if (
      limited &&
      (frame < playFrom ||
        frame >= playUntil ||
        Math.abs(video.currentTime * fps - frame) > 1)
    ) {
      const resume = frame >= playFrom && frame < playUntil ? frame : playFrom;
      video.currentTime = (resume + 0.2) / fps;
      setFrame(resume);
    }
    const report = (index: number) => {
      if (stopped || video.seeking) return;
      if (limited && index >= playUntil) {
        if (loop) {
          video.currentTime = (playFrom + 0.2) / fps;
          setFrame(playFrom);
        } else {
          video.pause();
          setFrame(playUntil);
          setPlaying(false);
          onLimit?.();
        }
      } else {
        setFrame(clamp(index, playFrom, playUntil));
      }
    };
    const tick = (_: number, info: VideoFrameCallbackMetadata) => {
      if (stopped) return;
      report(Math.round(info.mediaTime * fps));
      handle = video.requestVideoFrameCallback(tick);
    };
    const timer =
      typeof video.requestVideoFrameCallback === "function"
        ? 0
        : window.setInterval(
            () => report(Math.floor(video.currentTime * fps)),
            25,
          );
    if (!timer) handle = video.requestVideoFrameCallback(tick);
    video.play().catch((e) => {
      if (!stopped && e.name !== "AbortError") {
        setPlaying(false);
        setPreviewState("failed");
      }
    });
    return () => {
      stopped = true;
      video.pause();
      if (timer) clearInterval(timer);
      else video.cancelVideoFrameCallback(handle);
    };
  }, [preview, playing, fps, playFrom, playUntil, limited, loop, onLimit]);
  useEffect(() => {
    if (previewState !== "failed" || !playing || !stillReady) return;
    const step = Math.max(1, Math.round((fps * rate) / 12));
    const wait = window.setTimeout(
      () => {
        if (frame < playUntil) setFrame(Math.min(playUntil, frame + step));
        else if (loop) setFrame(playFrom);
        else setPlaying(false);
      },
      (1000 * step) / (fps * rate),
    );
    return () => clearTimeout(wait);
  }, [stillReady, previewState, frame, playing, rate, loop, playFrom, playUntil, fps]);
  return { el, attach };
}
