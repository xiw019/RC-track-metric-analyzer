"""Export a tracked clip from the local desktop app as CSV and JSON."""
import argparse
import csv
import io
import json
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = "http://127.0.0.1:8787"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(path):
    with http.open(LOCAL + path, timeout=180) as response:
        return response.read()


def select_clip(clip):
    sessions = json.loads(get("/api/activities"))
    entries = [
        source
        for session in sessions
        for run in session["runs"]
        for source in run["sources"]
        if source["available"] and source["tracked"]
    ]
    if clip is not None:
        key = clip.casefold()
        matches = [v for v in entries if key in (v["id"], v["asset_id"], v["name"].casefold())]
        entries = matches or [
            v for v in entries if re.sub(r"^[0-9a-f]{8}_", "", v["name"]).casefold() == key
        ]
        if not entries:
            raise SystemExit("No available tracked Run matches that name or ID.")
        if len(entries) > 1:
            raise SystemExit("Several Run sources match. Specify a source ID from " +
                             ", ".join(v["id"] for v in entries))
    for entry in entries:
        try:
            meta = json.loads(get("/api/videos/" + entry["id"]))
        except urllib.error.HTTPError as exc:
            if clip is None and exc.code in (404, 422):
                continue
            raise
        if meta["tracked"]:
            return meta
    raise SystemExit("Track a car in the selected recording before exporting." if clip
                     else "No tracked recordings found.")


def export(clip=None):
    health = json.loads(get("/api/health"))
    if health.get("app") != "RC Track Studio" or not health.get("desktop"):
        raise SystemExit("Start the RC Track Studio desktop server first.")
    meta = select_clip(clip)
    prefix = "/api/videos/" + meta["id"]
    raw = get(prefix + "/export/json")
    result = json.loads(raw)
    table = get(prefix + "/export/csv")
    text = table.decode("utf-8")
    count = sum(1 for _ in csv.DictReader(io.StringIO(text)))
    if not result["cars"] or count != sum(len(c["samples"]) for c in result["cars"]):
        raise SystemExit("Inconsistent tracking data. Finish analysis and export again.")
    exports = ROOT / "local_data" / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    # Use a new folder even for repeated exports of the same recording.
    out = Path(tempfile.mkdtemp(prefix=meta["id"] + "-", dir=exports))
    (out / "MiniZ_Track.csv").write_bytes(table)
    (out / "MiniZ_Track.json").write_bytes(raw)
    print(f"Exported {meta['name']} to {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", help="Recording name or Run source ID. Defaults to the first available tracked Run source.")
    try:
        export(parser.parse_args().clip)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Studio returned HTTP {exc.code}. Check the recording.") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Start RC Track Studio at {LOCAL} before exporting.") from exc
