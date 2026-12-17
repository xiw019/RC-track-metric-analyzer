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

## Release verification

Run `python dev.py release` on the exact source being packaged. This command covers all Python tests, Node tests, TypeScript, the production build and both Chrome exercises. It reuses the fresh build within that command. A failed test or build stops the release check. It makes no GitHub or installation changes.

Complete the remaining checks before marking a release verified.

1. Confirm the intended commit and successful CI results. Record the machine, device, inputs and options.
2. Use isolated copies of 0174, the white car and the Hong Kong pair. Compare raw samples, laps, telemetry, overhead images and CSV and JSON exports with the reference results. Follow the [comparison rules](HANDOFF.md#verification-checklist). Keep all private inputs and outputs outside Git.
3. In the actual package, check automatic calibration, detection, manual selection, tracking, cancellation, report playback and reopening a Run. Verify supported devices and languages. Record any environment you could not test.
4. For upgrades, verify backups, shortcut targets, version and library integrity. Keep installation on a personal machine separate from package testing. Follow the publication steps below and verify the public download.

## Releasing a platform

Each platform is built, tested and published when it is ready. A platform can ship a version later than the other one, or skip it.

| Platform | Tag | Release title | Built on |
| --- | --- | --- | --- |
| Windows x64 | `vX.Y.Z` | RC Track Studio X.Y.Z for Windows x64 | Windows, see [Build and test Studio](docs/Development.md#building-the-windows-app) |
| macOS (Apple silicon) | `vX.Y.Z-macos` | RC Track Studio X.Y.Z for macOS (Apple silicon) | Apple silicon Mac, `python3 apps/macos/build_studio.py` |

The Windows release stays marked Latest, because the README links to its installer. Publish other platforms with `--latest=false`.

A packaging-only fix, such as an installer or signing problem, gets a platform suffix and leaves the product version unchanged: `vX.Y.Z-windows.1` or `vX.Y.Z-macos.1`. Any change to `src/` or `frontend/` needs a new product version.

### Test versions

A test version lets people try a feature branch before it merges. Build it from that branch with `python3 apps/macos/build_studio.py --beta 1`. It has an amber icon, a BETA badge in the header and `-beta.1` in the file name. Tag it `vX.Y.Z-beta.1-macos` and publish it with `--prerelease --latest=false`. Do not link to it from the README.

Before publishing:

1. Tag the commit you built. The tag and the build must match.
2. Run the app on that platform with a real race video. Check automatic tiles, Find cars, tracking and Replay.
3. Attach the installer or disk image and a `SHA256SUMS` file. Download it again from the release page and verify the checksum.
4. Do not replace a published file after people may have downloaded it. Publish a suffixed fix instead.
