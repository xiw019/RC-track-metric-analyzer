# Releasing RC Track Studio

Features are developed once. Each platform is released on its own schedule.

## Where code lives

| Path | Contents | Platform-specific? |
| --- | --- | --- |
| `src/` | Engine: tracking, calibration, telemetry, API | No. Runtime differences, such as CUDA or Core ML, are capability checks covered by tests. |
| `frontend/` | Interface | No |
| `apps/entry.py`, `apps/common.py` | Desktop engine entry, shared staging, version and guide | No |
| `apps/guide/steps.txt` | Shared steps of the in-app guide | No |
| `apps/windows/` | WinForms window, installer, Windows build | Yes |
| `apps/macos/` | Swift window, Mac build | Yes |

A feature change should not touch `apps/windows` or `apps/macos`. If a feature needs a platform change, keep the platform part small and say so in the pull request.

## Branches

- `main` is the integration branch. Feature and experiment branches merge into it through pull requests, with `python -m unittest discover -s tests` and the frontend tests passing.
- Releases are tagged from `main`.
- To fix a released version without shipping unreleased work from `main`, branch `release/X.Y` from the release tag, fix it there, tag the fix, and merge the fix back into `main`.

## Versions

`VERSION` holds the product version, such as `0.3.7`. A product version names a set of features. It is the same on every platform.

```bash
python apps/set_version.py 0.3.7
```

The script also updates the C# version strings, which the Windows compiler cannot read from `VERSION`. Both build scripts stop when these disagree, and `tests/test_release.py` checks them.

## Releasing a platform

Each platform is built, tested and published when it is ready. A platform can ship a version later than the other one, or skip it.

| Platform | Tag | Release title | Built on |
| --- | --- | --- | --- |
| Windows x64 | `vX.Y.Z` | RC Track Studio X.Y.Z for Windows x64 | Windows, see [Build and test Studio](docs/Development.md#building-the-windows-app) |
| macOS (Apple silicon) | `vX.Y.Z-macos` | RC Track Studio X.Y.Z for macOS (Apple silicon) | Apple silicon Mac, `python3 apps/macos/build_studio.py` |

The Windows release stays marked Latest, because the README links to its installer. Publish other platforms with `--latest=false`.

A packaging-only fix, such as an installer or signing problem, gets a platform suffix and leaves the product version unchanged: `vX.Y.Z-windows.1` or `vX.Y.Z-macos.1`. Any change to `src/` or `frontend/` needs a new product version.

Before publishing:

1. Tag the commit you built. The tag and the build must match.
2. Run the app on that platform with a real race video. Check automatic tiles, Find cars, tracking and Replay.
3. Attach the installer or disk image and a `SHA256SUMS` file. Download it again from the release page and verify the checksum.
4. Do not replace a published file after people may have downloaded it. Publish a suffixed fix instead.
