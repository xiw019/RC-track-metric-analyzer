// Build a private, read-only session. No requests are needed to replay it.
import { build } from "esbuild";
import {
  createReadStream,
  readFileSync,
  appendFileSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

const folder = process.argv[2];
const bits = await build({
  entryPoints: ["src/Offline.tsx"],
  bundle: true,
  write: false,
  outdir: "out",
  minify: true,
  format: "iife",
  jsx: "automatic",
  define: { "process.env.NODE_ENV": '"production"' },
});
const asset = (ext) => bits.outputFiles.find((f) => f.path.endsWith(ext)).text;
const session = readFileSync(join(folder, "session.json"), "utf8").replaceAll(
  "<",
  "\\u003c",
);
const code = asset(".js").replaceAll(/<\/script/gi, "<\\/script");
const file = join(folder, "MiniZ_Track_Studio.html");
writeFileSync(
  file,
  '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Offline replay · RC Track Studio</title><style>' +
    asset(".css") +
    '</style></head><body><div id="root"></div><script type="application/json" id="session">' +
    session +
    "</script>",
  { flag: "wx" },
);
// Bound the size of individual strings for large recordings.
const stream = createReadStream(join(folder, "preview.mp4"), {
  highWaterMark: 768 * 1024,
});
for await (const chunk of stream) {
  appendFileSync(
    file,
    '<script type="application/octet-stream" class="clip">' +
      chunk.toString("base64") +
      "</script>",
  );
}
if (!stream.bytesRead) throw new Error("The MP4 preview is empty.");
appendFileSync(file, "<script>" + code + "</script></body></html>");
