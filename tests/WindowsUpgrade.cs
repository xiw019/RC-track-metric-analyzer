using System;
using System.IO;
using System.Linq;
using System.Reflection;

internal static class WindowsUpgrade {
    static void Check(bool ok, string name) {
        if (!ok) throw new Exception(name);
    }

    static string Install(string root, string suffix) {
        string dir = Directory.CreateDirectory(Path.Combine(root, Setup.Version + suffix)).FullName;
        File.Copy(Assembly.GetExecutingAssembly().Location, Path.Combine(dir, Setup.Launcher));
        Directory.CreateDirectory(Path.Combine(dir, "app"));
        File.WriteAllText(Path.Combine(dir, "app", "entry.py"), "test");
        Upgrade.RecordInstall(dir);
        return dir;
    }

    [STAThread]
    static void Main(string[] args) {
        var version = new Version(Setup.Version);
        string root = Directory.CreateDirectory(Path.Combine(args[0], "install")).FullName;
        string desktop = Directory.CreateDirectory(Path.Combine(args[0], "desktop")).FullName;
        string old = Install(root, "");
        string current = Install(root, " (2)");
        string duplicate = Install(root, " (3)");
        string portable = Install(root, " (4)");
        string extra = Install(root, " (5)");
        string unknown = Install(root, " (6)");
        string modified = Install(root, " (7)");
        File.WriteAllText(Path.Combine(portable, "portable.flag"), "");
        File.WriteAllText(Path.Combine(extra, "race.mp4"), "recording");
        File.Delete(Path.Combine(unknown, "studio.install"));
        File.AppendAllText(Path.Combine(modified, "app", "entry.py"), "edited");
        string library = Directory.CreateDirectory(Path.Combine(root, "Library")).FullName;
        File.WriteAllText(Path.Combine(library, "laps.csv"), "laps");
        var previous = Upgrade.Previous(root, current, version);
        Check(!previous.Contains(portable) && !previous.Contains(current), "portable or current");
        Check(Upgrade.Previous(root, current, new Version(0,0,0)).Count == 0, "downgrade");
        Setup.Shortcut(old, desktop, previous, true);
        Setup.Shortcut(current, desktop, previous, false);
        Check(Directory.GetFiles(desktop).Length == 1, "duplicate shortcut");
        Check(Upgrade.Cleanup(root, current, version) && Directory.Exists(old), "uncommitted update");
        // The record is created after the previous copies, as in Setup.
        File.Delete(Path.Combine(current, "studio.install"));
        Upgrade.RecordInstall(current);
        Upgrade.Schedule(current, previous.Concat(new[] {current, @"..\outside"}));
        string later = Install(root, " (8)");
        File.WriteAllText(Path.Combine(current, "extra"), "invalid");
        Check(!Upgrade.Cleanup(root, current, version) && Directory.Exists(old), "bad new installation");
        File.Delete(Path.Combine(current, "extra"));
        using (File.Open(Path.Combine(old, "app", "entry.py"), FileMode.Open, FileAccess.Read, FileShare.None)) {
            Check(!Upgrade.Cleanup(root, current, version), "locked file");
            Check(File.Exists(Path.Combine(old, Setup.Launcher)), "locked copy damaged");
            Check(!Directory.Exists(duplicate), "unused duplicate not removed");
        }
        Upgrade.Cleanup(root, current, version);
        Check(!Directory.Exists(old), "retry");
        foreach (var dir in new []{current, portable, extra, modified, unknown, later})
            Check(File.Exists(Path.Combine(dir, Setup.Launcher)), "unexpected removal " + dir);
        Check(File.ReadAllText(Path.Combine(library, "laps.csv")) == "laps", "library");
        Check(File.ReadAllText(Path.Combine(extra, "race.mp4")) == "recording", "recording");
    }
}
