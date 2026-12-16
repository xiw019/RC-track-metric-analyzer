using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

// Shared by Setup and the desktop host. Only Setup creates an installation record.
internal static class Upgrade {
    internal const string Launcher = "RCTrackStudio.exe";
    internal const string Product = "RC Track Studio";
    const string Record = "studio.install";
    internal static readonly string Root = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", Product);
    static readonly Regex Folder = new Regex(@"^(\d+\.\d+\.\d+)(?: \([1-9]\d*\))?$");

    static bool Linked(FileSystemInfo item) {
        return (item.Attributes & FileAttributes.ReparsePoint) != 0;
    }

    static bool IsApp(DirectoryInfo dir, Version version) {
        if (Linked(dir) || File.Exists(Path.Combine(dir.FullName, "portable.flag")) ||
            Directory.Exists(Path.Combine(dir.FullName, "Library"))) return false;
        var exe = new FileInfo(Path.Combine(dir.FullName, Launcher));
        if (!exe.Exists || Linked(exe)) return false;
        var info = FileVersionInfo.GetVersionInfo(exe.FullName);
        return info.ProductName == Product && info.FileVersion == version.ToString(3) + ".0";
    }

    internal static List<string> Previous(string root, string destination, Version current) {
        var prior = new List<string>();
        var parent = new DirectoryInfo(root);
        if (!parent.Exists || Linked(parent) || Linked(parent.Parent)) return prior;
        foreach (var dir in parent.EnumerateDirectories()) {
            Version version;
            if (String.Equals(dir.FullName, destination, StringComparison.OrdinalIgnoreCase) ||
                !Version.TryParse(Folder.Match(dir.Name).Groups[1].Value, out version) ||
                version > current) continue;
            try {
                if (IsApp(dir, version)) prior.Add(dir.FullName);
            } catch (IOException) {} catch (UnauthorizedAccessException) {}
        }
        return prior;
    }

    // Match the exact inventory. Avoid reading gigabytes of runtime binaries on every update.
    // Never descend into a junction or include a new user folder in the removal plan.
    sealed class Inventory {
        readonly List<FileInfo> files = new List<FileInfo>();
        readonly List<DirectoryInfo> folders = new List<DirectoryInfo>();
        readonly List<string> rows = new List<string>();
        internal readonly string Digest;

        internal Inventory(DirectoryInfo root) {
            Scan(root, "");
            rows.Sort(StringComparer.Ordinal);
            using (var sha = SHA256.Create()) {
                byte[] data = Encoding.UTF8.GetBytes(String.Concat(rows));
                Digest = BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
            }
        }

        void Scan(DirectoryInfo dir, string prefix) {
            int count = 0;
            foreach (var item in dir.EnumerateFileSystemInfos()) {
                if (Linked(item)) throw new IOException("Linked files are not managed by Setup.");
                count++;
                var child = item as DirectoryInfo;
                if (child != null) {
                    Scan(child, prefix + item.Name + "/");
                } else {
                    var file = (FileInfo)item;
                    files.Add(file);
                    string name = prefix + item.Name;
                    if (name != Record)
                        rows.Add(name + "\t" + file.Length.ToString(CultureInfo.InvariantCulture) + "\n");
                }
            }
            if (count == 0) throw new IOException("Unexpected empty folder.");
            folders.Add(dir);
        }

        internal void Remove() {
            // Check every file before touching the launcher. A running host or worker locks its image.
            foreach (var file in files) {
                if (file.IsReadOnly) throw new IOException("Protected file.");
                using (file.Open(FileMode.Open, FileAccess.ReadWrite, FileShare.None)) {}
            }
            // Delete only enumerated files. A newly added file prevents its directory from being removed.
            foreach (var file in files.OrderBy(f => f.Name == Launcher ? 0 : 1)) file.Delete();
            foreach (var dir in folders) dir.Delete(false);
        }
    }

    static bool Matches(DirectoryInfo dir, string digest) {
        string record = Path.Combine(dir.FullName, Record);
        if (File.Exists(record)) return File.ReadLines(record).FirstOrDefault() == digest;
        // Original Windows releases predate the record. Each row lists the version
        // and the inventory digests for the published CPU and GPU packages.
        string version = Folder.Match(dir.Name).Groups[1].Value;
        using (var data = Assembly.GetExecutingAssembly().GetManifestResourceStream("legacy.installs"))
        using (var reader = new StreamReader(data)) {
            string line;
            while ((line = reader.ReadLine()) != null) {
                var parts = line.Split(' ');
                if (parts.Length == 3 && parts[0] == version &&
                    (parts[1] == digest || parts[2] == digest)) return true;
            }
        }
        return false;
    }

    internal static void RecordInstall(string stage) {
        var inventory = new Inventory(new DirectoryInfo(stage));
        File.WriteAllLines(Path.Combine(stage, Record), new[] {inventory.Digest});
    }

    internal static void Schedule(string destination, IEnumerable<string> previous) {
        File.AppendAllLines(Path.Combine(destination, Record), previous.Select(p => Path.GetFileName(p)));
    }

    // Only names captured before this installation are eligible. Never accept paths from the record.
    internal static bool Cleanup(string root, string destination, Version version) {
        var current = new DirectoryInfo(destination);
        if (!String.Equals(current.Parent.FullName, root, StringComparison.OrdinalIgnoreCase) ||
            Linked(current.Parent) || Linked(current.Parent.Parent) || !IsApp(current, version)) return false;
        var record = new FileInfo(Path.Combine(current.FullName, Record));
        if (!record.Exists || Linked(record)) return false;
        var lines = File.ReadAllLines(record.FullName);
        if (lines.Length <= 1) return true;
        var pending = new HashSet<string>(lines.Skip(1), StringComparer.OrdinalIgnoreCase);
        var candidates = Previous(root, current.FullName, version)
            .Select(path => new DirectoryInfo(path))
            .Where(d => pending.Contains(d.Name) && d.CreationTimeUtc <= record.CreationTimeUtc).ToList();
        if (candidates.Count == 0) return true;
        if (new Inventory(current).Digest != lines[0]) return false;
        bool complete = true;
        foreach (var dir in candidates) {
            try {
                var inventory = new Inventory(dir);
                if (!Matches(dir, inventory.Digest)) { complete = false; continue; }
                inventory.Remove();
            } catch (IOException) { complete = false; }
              catch (UnauthorizedAccessException) { complete = false; }
        }
        return complete;
    }

    internal static void Retry(string directory, Action<string> log) {
        try {
            var dir = new DirectoryInfo(directory);
            if (dir.Parent == null || !String.Equals(dir.Parent.FullName, Root, StringComparison.OrdinalIgnoreCase)) return;
            var version = Assembly.GetExecutingAssembly().GetName().Version;
            Cleanup(Root, dir.FullName, new Version(version.Major, version.Minor, version.Build));
        } catch (Exception ex) { log(ex.Message); }
    }
}
