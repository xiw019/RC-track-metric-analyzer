import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import { clamp } from "./clamp";

type Clock = {
  src: string;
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
  nextPart?: () => void;
};
export function usePlaybackClock({
  src,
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
  nextPart,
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
  const [media, setMedia] = useState<{ src: string; failed: boolean }>();
  if (media && media.src !== src) setMedia(undefined);
  const preview = media?.failed === false;
  const failed = media?.failed === true;
  const loaded = () => setMedia({ src, failed: false });
  function fail() {
    setPlaying(false);
    setMedia({ src, failed: true });
  }
  const finish = useEffectEvent(() => {
    if (nextPart) return nextPart();
    setFrame(playUntil);
    setPlaying(false);
  });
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
    const active = () => !stopped && el.current === video;
    const play = () => video.play().catch((e) => {
      if (active() && e.name !== "AbortError") fail();
    });
    // A clip can end before the browser reports its final frame.
    const end = () => {
      if (!active()) return;
      if (limited && loop) {
        video.currentTime = (playFrom + 0.2) / fps;
        setFrame(playFrom);
        if (video.paused) play();
      } else {
        stopped = true;
        video.pause();
        finish();
      }
    };
    video.addEventListener("ended", end);
    const report = (index: number) => {
      if (!active() || video.seeking) return;
      if (limited && index >= playUntil) end();
      else setFrame(clamp(index, playFrom, playUntil));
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
    play();
    return () => {
      stopped = true;
      video.removeEventListener("ended", end);
      video.pause();
      if (timer) clearInterval(timer);
      else video.cancelVideoFrameCallback(handle);
    };
  }, [preview, playing, fps, playFrom, playUntil, limited, loop]);
  useEffect(() => {
    if (!failed || !playing || !stillReady) return;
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
  }, [stillReady, failed, frame, playing, rate, loop, playFrom, playUntil, fps]);
  const video = { ref: attach, muted: true, playsInline: true, loop: loop && !limited, onError: fail };
  return { el, video, loaded, ready: preview, failed };
}
