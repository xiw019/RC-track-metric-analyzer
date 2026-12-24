import type { VideoAsset } from "../types";

const extensions = [".mp4", ".mov", ".avi", ".webm", ".mkv"];
export const videoAccept = extensions.join(",");

export function validateVideo({ name, size }: Pick<File, "name" | "size">) {
  if (!size || size > 512 * 1024 ** 2)
    throw new Error("Choose a nonempty video up to 512 MB.");
  const lower = name.toLowerCase();
  if (!extensions.some((extension) => lower.endsWith(extension)))
    throw new Error("Choose an MP4, MOV, AVI, MKV or WebM video.");
}

export async function uploadVideo(file: File, progress: (n: number) => void) {
  validateVideo(file);
  return new Promise<VideoAsset>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/videos");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(e.loaded / e.total);
    };
    xhr.onerror = () =>
      reject(new Error("Connection lost. Check the local server."));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else
        reject(
          new Error(
            xhr.status === 422
              ? "Could not read this video. Try an H.264 MP4 file."
              : xhr.response?.detail || "Import failed. Try again.",
          ),
        );
    };
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}
