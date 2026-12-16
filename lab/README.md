# Tracking lab

Run Studio's tracking engines offline, without the web server, and look for errors.

```bash
python -m lab.run VIDEO --start 6000 --frames 2400 --boxes runs/boxes.json --engine auto --out runs/x
python -m lab.diagnose runs/x/tracks.json   # coverage, gaps, implausible jumps, merged cars
python -m lab.render runs/x/tracks.json     # crops around the events for visual review
python -m lab.identity runs/x/tracks.json   # paint colour against each car's first frames
python -m lab.camera VIDEO --start 0        # camera movement against the first frame
```

`--cars N` seeds from Find cars instead of `--boxes`. Results go to `runs/`, which is not tracked.

These checks need no ground truth, so they only find errors that are physically
impossible. A car that changes identity on a smooth path passes all of them.

Findings are in [RESULTS.md](RESULTS.md). Experimental engines for `--engine`:
`mixed-learn` (several cars, some dark) and `duo` with `--stabilize` (one car, handheld phone).
`auto` is what Studio does by default.

Studio's own environment is enough for these. `reid_bench`, `reid_online`, `guard*`, `stress`,
`mot_track`, `multicue` and `sam_track` (with `--memory samurai|dam|samurai-drm`) also need scipy, scikit-learn, torch, transformers, trackers and supervision.
Install those in a separate environment: supervision can replace the OpenCV build that has CSRT.
