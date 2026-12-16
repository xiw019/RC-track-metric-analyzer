"""Run the actual installer and cleanup code against disposable installations."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ROOT / "apps" / "windows"


@unittest.skipUnless(os.name == "nt", "Requires Windows shell links")
class WindowsUpgradeTests(unittest.TestCase):
    def test_upgrade(self):
        compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "test.exe"
            subprocess.run([
                str(compiler), "/nologo", "/platform:x64", "/main:WindowsUpgrade", "/out:" + str(exe),
                "/reference:System.IO.Compression.dll",
                "/resource:" + str(WINDOWS / "legacy-installs.txt") + ",legacy.installs",
                str(WINDOWS / "Setup.cs"), str(WINDOWS / "Upgrade.cs"),
                str(ROOT / "tests" / "WindowsUpgrade.cs")
            ], check=True)
            subprocess.run([str(exe), temp], check=True, timeout=60)
            shortcut = Path(temp) / "desktop" / "RC Track Studio.lnk"
            expected = Path(temp) / "install" / ((ROOT / "VERSION").read_text().strip() + " (2)")
            result = subprocess.check_output([
                "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "(New-Object -ComObject WScript.Shell).CreateShortcut($env:TEST_LINK).TargetPath",
            ], env={**os.environ, "TEST_LINK": str(shortcut)}, text=True)
            # Windows can expand an abbreviated TEMP path when saving a shortcut.
            target = Path(result.strip())
            launcher = expected / "RCTrackStudio.exe"
            self.assertTrue(target.samefile(launcher), f"{target} does not point to {launcher}")
