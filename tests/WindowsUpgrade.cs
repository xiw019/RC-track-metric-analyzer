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
        // A CPU build must still validate the optional GPU archive before extraction.
        string archive = Path.Combine(args[0], "RC-Track-Studio-0.3.0-AI.zip");
        var flags = BindingFlags.NonPublic | BindingFlags.Static;
        var sizes = (long[])typeof(Setup).GetField("PartSizes", flags).GetValue(null);
        var digests = (string[])typeof(Setup).GetField("PartHashes", flags).GetValue(null);
        // Exercise both archive layouts with two tiny parts in this test process only.
        var token = System.Threading.CancellationToken.None;
        for (int i = 0; i < 2; i++) {
            byte[] part = System.Text.Encoding.ASCII.GetBytes(i == 0 ? "abc" : "de");
            sizes[i] = part.Length;
            using (var sha = System.Security.Cryptography.SHA256.Create())
                digests[i] = BitConverter.ToString(sha.ComputeHash(part)).Replace("-", "");
            File.WriteAllBytes(archive + (i == 0 ? ".001" : ".002"), part);
        }
        using (var parts = Setup.PreparePack(Setup.LocalPack, null, token))
            Check(parts.Length == 5 && parts.ReadByte() == 'a', "joined GPU parts");
        File.WriteAllText(archive, "abcde");
        using (var zip = Setup.PreparePack(Setup.LocalPack, null, token))
            Check(zip.Length == 5 && zip.ReadByte() == 'a', "offline GPU archive");
        foreach (string corrupt in new[] { "xbcde", "abcdx", "abcd", "abcdef" }) {
            File.WriteAllText(archive, corrupt);
            try {
                using (Setup.PreparePack(Setup.LocalPack, null, token))
                    throw new Exception("corrupt GPU archive accepted");
            } catch (InvalidDataException) {}
        }
        var version = new Version(Setup.Version);
        string root = Directory.CreateDirectory(Path.Combine(args[0], "install")).FullName;
        string desktop = Directory.CreateDirectory(Path.Combine(args[0], "desktop")).FullName;
        string old = Install(root, "");
        string current = Path.Combine(root, Setup.Version + " (2)");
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
        Directory.Move(Install(root, " staged"), current);
        Setup.Shortcut(old, desktop, previous, true);
        Setup.Shortcut(current, desktop, previous, false);
        Check(Directory.GetFiles(desktop).Length == 1, "duplicate shortcut");
        Check(Upgrade.Cleanup(root, current, version) && Directory.Exists(old), "uncommitted update");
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
