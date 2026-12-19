// Windows x64 per-user installer. Compile with the .NET Framework C# compiler
// and embed the staged application using /resource:<archive>,studio.zip.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("RC Track Studio Setup")]
[assembly: AssemblyProduct("RC Track Studio")]
[assembly: AssemblyVersion("0.4.18.0")]
[assembly: AssemblyFileVersion("0.4.18.0")]

internal static class Setup {
    internal const string Product = Upgrade.Product;
    internal const string Version = "0.4.18";
    internal const string Launcher = Upgrade.Launcher;

    [DllImport("user32.dll")]
    private static extern bool SetProcessDPIAware();

    [STAThread]
    private static int Main(string[] args) {
        try {
            if (args.Length != 0) {
                if (args.Length != 2 || !args[0].Equals("/extract", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("Usage: Setup.exe /extract <empty directory>");
                using (var pack = PreparePack(LocalPack, null, CancellationToken.None))
                    Extract(args[1], null, pack);
                return 0;
            }
            SetProcessDPIAware();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupWindow());
            return 0;
        } catch (Exception ex) {
            if (args.Length == 0)
                MessageBox.Show(ex.Message, Product + " Setup", MessageBoxButtons.OK, MessageBoxIcon.Error);
            else
                Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }

    private static readonly Regex Reserved = new Regex(
        @"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private static string SafePath(string root, string name) {
        string relative = name.Replace('/', '\\').TrimEnd('\\');
        foreach (string part in relative.Split('\\')) {
            if (part.Length == 0 || part.EndsWith(".") || part.EndsWith(" ") ||
                part.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || Reserved.IsMatch(part))
                throw new InvalidDataException("Invalid package path: " + name);
        }
        string path = Path.GetFullPath(Path.Combine(root, relative));
        if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("A package entry is outside the destination.");
        return path;
    }

    internal enum Pack { None, Archive, Parts, Download }
    // The GPU runtime is versioned independently. Reuse the verified pack.
    private const string PackVersion = "0.3.0";
    private const string Name = "RC-Track-Studio-" + PackVersion + "-AI.zip";
    private const string Release = "https://github.com/xiw019/RC-track-metric-analyzer/releases/download/v" + PackVersion + "/";
    private static readonly string AddOn = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, Name);
    private static readonly long[] PartSizes = { 1500000000L, 1534642186L };

    internal static Pack LocalPack {
        get {
            if (File.Exists(AddOn)) return Pack.Archive;
            if (File.Exists(AddOn + ".001") || File.Exists(AddOn + ".002")) return Pack.Parts;
            return Pack.None;
        }
    }

    private static void CopyPart(Stream source, Stream output, int index, IProgress<int> progress,
                                 CancellationToken cancel) {
        byte[] buffer = new byte[128 * 1024];
        long remaining = PartSizes[index], total = PartSizes.Sum();
        int last = -1;
        while (remaining > 0) {
            cancel.ThrowIfCancellationRequested();
            int read = source.Read(buffer, 0, (int)Math.Min(remaining, buffer.Length));
            if (read == 0) throw new InvalidDataException("Incomplete GPU pack download.");
            output.Write(buffer, 0, read);
            remaining -= read;
            int percent = (int)(output.Position * 100 / total);
            if (progress != null && last != percent) progress.Report(percent);
            last = percent;
        }
        if (source.ReadByte() != -1) throw new InvalidDataException("Incorrect GPU pack size.");
    }

    private static void DownloadPart(string suffix, Stream output, int index, IProgress<int> progress,
                                     CancellationToken cancel) {
        var request = (HttpWebRequest)WebRequest.Create(Release + Name + suffix);
        request.UserAgent = "RC-Track-Studio-Setup/" + Version;
        request.Timeout = request.ReadWriteTimeout = 60000;
        using (cancel.Register(request.Abort))
        using (var response = (HttpWebResponse)request.GetResponse()) {
            if (response.ResponseUri.Scheme != Uri.UriSchemeHttps || response.StatusCode != HttpStatusCode.OK ||
                (response.ContentLength >= 0 && response.ContentLength != PartSizes[index]))
                throw new InvalidDataException("Unexpected GitHub response for the GPU pack.");
            using (var input = response.GetResponseStream())
                CopyPart(input, output, index, progress, cancel);
        }
    }

    internal static FileStream PreparePack(Pack choice, IProgress<int> progress, CancellationToken cancel) {
        if (choice == Pack.None) return null;
        // Keep the same exclusive temporary file open through verification and extraction.
        var file = choice == Pack.Archive ? File.OpenRead(AddOn)
            : new FileStream(Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()), FileMode.CreateNew,
                             FileAccess.ReadWrite, FileShare.None, 131072, FileOptions.DeleteOnClose);
        try {
            if (choice == Pack.Download) ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            if (choice != Pack.Archive) {
                for (int i = 0; i < PartSizes.Length; i++) {
                    cancel.ThrowIfCancellationRequested();
                    string suffix = i == 0 ? ".001" : ".002";
                    if (choice == Pack.Download) DownloadPart(suffix, file, i, progress, cancel);
                    else {
                        var part = new FileInfo(AddOn + suffix);
                        if (!part.Exists || part.Length != PartSizes[i])
                            throw new InvalidDataException("Place both complete GPU parts (.001 and .002) beside Setup.");
                        using (var input = part.OpenRead()) CopyPart(input, file, i, progress, cancel);
                    }
                }
            }
            cancel.ThrowIfCancellationRequested();
            file.Position = 0;
            if (progress != null) progress.Report(100);
            VerifyPack(file);
            cancel.ThrowIfCancellationRequested();
            return file;
        } catch {
            file.Dispose();
            cancel.ThrowIfCancellationRequested();
            throw;
        }
    }

    // Only accept an add-on whose digest was pinned at setup build time.
    private static void VerifyPack(Stream stream) {
        using (var hash = System.Security.Cryptography.SHA256.Create())
        using (var resource = Assembly.GetExecutingAssembly().GetManifestResourceStream("ai.sha256")) {
            if (resource == null) throw new InvalidDataException("This setup does not accept an AI pack.");
            string expected;
            using (var reader = new StreamReader(resource)) expected = reader.ReadToEnd().Trim();
            string actual = BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "");
            if (!String.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("AI pack mismatch. Use the matching pack or run setup without it.");
            stream.Position = 0;
        }
    }

    private static void ExtractPack(string root, IProgress<int> progress, Stream stream) {
        using (var zip = new ZipArchive(stream, ZipArchiveMode.Read)) {
            long size = zip.Entries.Sum(f => f.Length), done = 0;
            int last = -1;
            foreach (var entry in zip.Entries) {
                string path = SafePath(root, entry.FullName);
                if (!path.StartsWith(root + "ai\\", StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Invalid AI pack entry.");
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                using (var input = entry.Open())
                using (var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                    input.CopyTo(output);
                    if (output.Length != entry.Length) throw new InvalidDataException("Incomplete AI pack.");
                }
                done += entry.Length;
                int percent = (int)(10 + done * 90 / Math.Max(1L, size));
                if (progress != null && last != percent) progress.Report(percent);
                last = percent;
            }
        }
    }

    internal static void Extract(string target, IProgress<int> progress, Stream pack) {
        bool withPack = pack != null;
        if (String.IsNullOrWhiteSpace(target)) throw new ArgumentException("Choose an empty destination.");
        string root = Path.GetFullPath(target).TrimEnd('\\') + "\\";
        if (root == Path.GetPathRoot(root)) throw new ArgumentException("Choose a folder below the drive root.");
        using (Stream data = Assembly.GetExecutingAssembly().GetManifestResourceStream("studio.zip")) {
            if (data == null) throw new InvalidDataException("Missing application archive.");
            using (var zip = new ZipArchive(data, ZipArchiveMode.Read)) {
                var files = new Dictionary<string, ZipArchiveEntry>(StringComparer.OrdinalIgnoreCase);
                foreach (ZipArchiveEntry entry in zip.Entries) {
                    string path = SafePath(root, entry.FullName);
                    if (!entry.FullName.EndsWith("/") && !entry.FullName.EndsWith("\\"))
                        files.Add(path, entry);
                }
                foreach (string required in new[] {Launcher, @"python\pythonw.exe", @"app\entry.py"}) {
                    if (!files.ContainsKey(root + required))
                        throw new InvalidDataException("Incomplete application archive. Missing " + required);
                }
                var folder = Directory.CreateDirectory(root);
                if ((folder.Attributes & FileAttributes.ReparsePoint) != 0 || folder.EnumerateFileSystemInfos().Any())
                    throw new IOException("Choose an empty folder that is not a link.");
                long size = files.Values.Sum(f => f.Length), done = 0;
                int last = -1;
                foreach (var file in files) {
                    Directory.CreateDirectory(Path.GetDirectoryName(file.Key));
                    using (Stream input = file.Value.Open())
                    using (var output = new FileStream(file.Key, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                        input.CopyTo(output);
                        if (output.Length != file.Value.Length)
                            throw new InvalidDataException("Incomplete file: " + file.Value.FullName);
                    }
                    done += file.Value.Length;
                    int percent = (int)(done * (withPack ? 10 : 100) / Math.Max(1L, size));
                    if (progress != null && last != percent) progress.Report(percent);
                    last = percent;
                }
            }
        }
        if (withPack) ExtractPack(root, progress, pack);
    }

    internal static string FreeName(string directory, string name, string extension) {
        for (int n = 1; n <= 1000; n++) {
            string path = Path.Combine(directory, name + (n == 1 ? "" : " (" + n + ")") + extension);
            if (!Directory.Exists(path) && !File.Exists(path)) return path;
        }
        throw new IOException("No available destination in " + directory);
    }

    // Use the Windows shell-link COM interface directly, without a script host.
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    private class ShellLink {}

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    private interface IShellLinkW {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder path,
                     int capacity, IntPtr data, uint flags);
        void GetIDList();
        void SetIDList();
        void GetDescription();
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetWorkingDirectory();
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string path);
        void GetArguments();
        void SetArguments();
        void GetHotkey();
        void SetHotkey();
        void GetShowCmd();
        void SetShowCmd();
        void GetIconLocation();
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
        void SetRelativePath();
        void Resolve();
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
    }

    internal static void Shortcut(string directory, string destination, List<string> previous, bool create) {
        if (String.IsNullOrEmpty(destination)) throw new IOException("Windows could not locate the shortcut folder.");
        var targets = new HashSet<string>(previous.Select(p => Path.Combine(p, Launcher)),
                                          StringComparer.OrdinalIgnoreCase);
        bool updated = false;
        foreach (var file in Directory.EnumerateFiles(destination, Product + "*.lnk")) {
            if (!Regex.IsMatch(Path.GetFileName(file), @"^RC Track Studio( \(\d+\))?\.lnk$", RegexOptions.IgnoreCase)
                || (File.GetAttributes(file) & FileAttributes.ReparsePoint) != 0) continue;
            IShellLinkW existing = (IShellLinkW)new ShellLink();
            try {
                var saved = (IPersistFile)existing;
                saved.Load(file, 0);
                var path = new System.Text.StringBuilder(32768);
                existing.GetPath(path, path.Capacity, IntPtr.Zero, 4);
                if (!targets.Contains(path.ToString())) continue;
                string target = Path.Combine(directory, Launcher);
                existing.SetPath(target);
                existing.SetWorkingDirectory(directory);
                existing.SetIconLocation(target, 0);
                saved.Save(file, true);
                updated = true;
            } finally { Marshal.ReleaseComObject(existing); }
        }
        if (updated || !create) return;
        string exe = Path.Combine(directory, Launcher);
        string temp = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".lnk");
        IShellLinkW link = (IShellLinkW)new ShellLink();
        try {
            link.SetPath(exe);
            link.SetWorkingDirectory(directory);
            link.SetIconLocation(exe, 0);
            link.SetDescription(Product);
            ((IPersistFile)link).Save(temp, true);
        } finally {
            Marshal.ReleaseComObject(link);
        }
        // Move cannot overwrite an existing shortcut, even on concurrent installs.
        File.Move(temp, FreeName(destination, Product, ".lnk"));
    }
}

internal sealed class SetupWindow : Form {
    private static readonly Color Accent = Color.FromArgb(141, 185, 255);
    private static readonly Color Primary = Color.FromArgb(39, 94, 204);
    private static readonly Color PanelColor = Color.FromArgb(33, 43, 57);
    private static readonly Color Muted = Color.FromArgb(164, 176, 193);
    private readonly string destination;
    private readonly Label title, status;
    private readonly CheckBox desktop, menu, gpu;
    private readonly Setup.Pack localPack = Setup.LocalPack;
    private CancellationTokenSource preparing;
    private readonly Button primary, secondary;
    private readonly Panel fill;
    private bool running, installed;

    private Label Caption(string text, int top, int height, float size, Color color, FontStyle style) {
        var label = new Label {
            Text = text, Left = 30, Top = top, Width = 500, Height = height,
            Font = new Font("Segoe UI", size, style), ForeColor = color,
            TextAlign = ContentAlignment.MiddleLeft, AutoEllipsis = true, UseMnemonic = false
        };
        Controls.Add(label);
        return label;
    }

    private Button ActionButton(string text, int left, bool accent) {
        var button = new Button {
            Text = text, Left = left, Top = 352, Width = 130, Height = 40,
            BackColor = accent ? Primary : PanelColor, ForeColor = this.ForeColor,
            FlatStyle = FlatStyle.Flat, Font = new Font("Segoe UI", 10f, FontStyle.Bold), Cursor = Cursors.Hand
        };
        button.FlatAppearance.BorderSize = 0;
        Controls.Add(button);
        return button;
    }

    internal SetupWindow() {
        AutoScaleDimensions = new SizeF(96f, 96f);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(560, 418);
        Text = Setup.Product + " Setup";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Color.FromArgb(14, 19, 27);
        ForeColor = Color.White;
        Font = new Font("Segoe UI", 10f);
        destination = Setup.FreeName(Upgrade.Root, Setup.Version, "");
        Caption("///   RC TRACK STUDIO     " + Setup.Version + "   /   WINDOWS x64", 19, 26, 10f, Accent,
                FontStyle.Bold);
        title = Caption("Install RC Track Studio", 53, 43, 21f, ForeColor, FontStyle.Bold);
        bool nvidia = File.Exists(Path.Combine(Environment.SystemDirectory, "nvidia-smi.exe")) ||
            File.Exists(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                                     @"NVIDIA Corporation\NVSMI\nvidia-smi.exe"));
        status = Caption(nvidia
            ? "NVIDIA driver detected. We recommend the GPU pack for RF-DETR."
            : "Offline RF-DETR runs on CPU. The optional GPU pack requires an NVIDIA GPU.", 99, 44,
                         10.5f, Muted, FontStyle.Regular);
        Caption("INSTALL LOCATION    /    Replaces older Studio versions and keeps your library", 154, 19,
                8.5f, Muted, FontStyle.Bold);
        Caption(destination, 175, 44, 9.5f, ForeColor, FontStyle.Regular);
        desktop = new CheckBox { Text = "Desktop shortcut", Left = 30, Top = 231, Width = 202, Checked = true };
        menu = new CheckBox { Text = "Start menu shortcut", Left = 244, Top = 231, Width = 250, Checked = true };
        gpu = new CheckBox { Left = 30, Top = 264, Width = 500, Height = 46,
            Checked = localPack != Setup.Pack.None || (nvidia &&
                Upgrade.Previous(Upgrade.Root, destination, new Version(Setup.Version))
                       .Any(p => File.Exists(Path.Combine(p, @"ai\torch\lib\torch_cuda.dll")))),
            Text = localPack == Setup.Pack.None
                ? "Download NVIDIA GPU pack from GitHub (3.03 GB)\r\nAllow 10 GB of free space during setup."
                : "Install the local NVIDIA GPU pack" + (localPack == Setup.Pack.Parts
                ? " (.001 and .002)\r\nAllow 10 GB of free space during setup." : " (allow 6 GB of free space).") };
        var track = new Panel { Left = 30, Top = 321, Width = 500, Height = 4, BackColor = PanelColor };
        fill = new Panel { Dock = DockStyle.Left, Width = 0, BackColor = Accent };
        track.Controls.Add(fill);
        Controls.AddRange(new Control[] { desktop, menu, gpu, track });
        primary = ActionButton("Install", 400, true);
        secondary = ActionButton("Cancel", 259, false);
        secondary.Click += (s, e) => {
            if (preparing != null) {
                secondary.Enabled = false;
                preparing.Cancel();
            } else Close();
        };
        primary.Click += Install;
        FormClosing += (s, e) => e.Cancel = running;
        AcceptButton = primary;
        CancelButton = secondary;
    }

    private async void Install(object sender, EventArgs args) {
        if (installed) {
            try {
                Process.Start(new ProcessStartInfo(Path.Combine(destination, Setup.Launcher)) {
                    UseShellExecute = false, WorkingDirectory = destination
                });
                Close();
            } catch (Exception e) { MessageBox.Show(this, e.Message, "Could not open RC Track Studio"); }
            return;
        }
        if (running) return;
        running = true;
        primary.Enabled = desktop.Enabled = menu.Enabled = gpu.Enabled = false;
        Setup.Pack choice = !gpu.Checked ? Setup.Pack.None
            : localPack == Setup.Pack.None ? Setup.Pack.Download : localPack;
        fill.Width = 0;
        secondary.Text = "Cancel";
        title.Text = "Preparing RC Track Studio";
        IProgress<int> progress = new Progress<int>(p => {
            if (!running) return;
            fill.Width = fill.Parent.ClientSize.Width * p / 100;
            status.Text = "Unpacking application files    " + p + "%";
        });
        try {
            preparing = new CancellationTokenSource();
            CancellationToken token = preparing.Token;
            string action = choice == Setup.Pack.Download ? "Downloading from GitHub" : "Joining local files";
            status.Text = choice == Setup.Pack.None ? "Preparing offline setup"
                : choice == Setup.Pack.Archive ? "Checking GPU pack" : action;
            IProgress<int> prepareProgress = new Progress<int>(p => {
                if (preparing == null) return;
                fill.Width = fill.Parent.ClientSize.Width * p / 100;
                status.Text = p == 100 ? "Checking GPU pack SHA-256" : action + "    " + p + "%";
            });
            string stage = Path.Combine(Path.GetDirectoryName(destination), ".stage-" + Guid.NewGuid().ToString("N"));
            var version = new Version(Setup.Version);
            var previous = Upgrade.Previous(Upgrade.Root, destination, version);
            using (var pack = await Task.Run(() => Setup.PreparePack(choice, prepareProgress, token))) {
                token.ThrowIfCancellationRequested();
                preparing.Dispose();
                preparing = null;
                secondary.Enabled = false;
                fill.Width = 0;
                title.Text = "Installing RC Track Studio";
                status.Text = "Unpacking application files";
                await Task.Run(() => {
                    Setup.Extract(stage, progress, pack);
                    Upgrade.RecordInstall(stage);
                    Directory.Move(stage, destination);
                });
            }
            installed = true;
            int failures = 0;
            foreach (var folder in new[] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs }) {
                bool create = folder == Environment.SpecialFolder.Programs ? menu.Checked : desktop.Checked;
                try {
                    Setup.Shortcut(destination, Environment.GetFolderPath(folder, Environment.SpecialFolderOption.Create),
                                   previous, create);
                }
                catch (Exception) { failures++; }
            }
            bool clean = previous.Count == 0;
            if (failures == 0 && !clean) {
                title.Text = "Finishing the update";
                status.Text = "Removing previous versions";
                try {
                    Upgrade.Schedule(destination, previous);
                    clean = await Task.Run(() => Upgrade.Cleanup(Upgrade.Root, destination, version));
                }
                catch (Exception) { clean = false; }
            }
            title.Text = "Ready to race";
            status.Text = failures != 0 ? "Installed. Some shortcuts could not be updated. Previous versions were kept."
                : !clean ? "Installed. Close any older Studio windows and open the new app to retry cleanup. Custom folders are kept."
                : "Installation complete. Your library is ready.";
            primary.Text = "Open app";
            fill.Width = fill.Parent.ClientSize.Width;
        } catch (Exception e) {
            if (preparing != null) {
                bool cancelled = preparing.IsCancellationRequested;
                preparing.Dispose();
                preparing = null;
                gpu.Checked = false;
                desktop.Enabled = menu.Enabled = gpu.Enabled = true;
                fill.Width = 0;
                title.Text = cancelled ? "GPU setup cancelled" : "GPU pack unavailable";
                status.Text = "Choose Install to continue on CPU, or select the GPU pack again to retry.";
                if (!cancelled) MessageBox.Show(this, e.Message, "Could not prepare the GPU pack");
            } else {
                title.Text = "Installation stopped";
                status.Text = e.Message;
                primary.Visible = false;
            }
        } finally {
            running = false;
            secondary.Text = "Close";
            primary.Enabled = secondary.Enabled = true;
        }
    }
}
