// Windows x64 per-user installer. Compile with the .NET Framework C# compiler
// and embed the staged application using /resource:<archive>,studio.zip.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("RC Track Studio Setup")]
[assembly: AssemblyProduct("RC Track Studio")]
[assembly: AssemblyVersion("0.3.0.0")]
[assembly: AssemblyFileVersion("0.3.0.0")]

internal static class Setup {
    internal const string Product = "RC Track Studio";
    internal const string Version = "0.3.0";
    internal const string Launcher = "RCTrackStudio.exe";

    [DllImport("user32.dll")]
    private static extern bool SetProcessDPIAware();

    [STAThread]
    private static int Main(string[] args) {
        try {
            if (args.Length != 0) {
                if (args.Length != 2 || !args[0].Equals("/extract", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("Usage: Setup.exe /extract <empty directory>");
                Extract(args[1], null);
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

    internal static readonly string AddOn = Path.Combine(AppDomain.CurrentDomain.BaseDirectory,
        "RC-Track-Studio-" + Version + "-AI.zip");

    // Only accept an add-on whose digest was pinned at setup build time.
    private static void ExtractPack(string root, IProgress<int> progress) {
        using (var stream = File.OpenRead(AddOn))
        using (var hash = System.Security.Cryptography.SHA256.Create())
        using (var resource = Assembly.GetExecutingAssembly().GetManifestResourceStream("ai.sha256")) {
            if (resource == null) throw new InvalidDataException("This setup does not accept an AI pack.");
            string expected;
            using (var reader = new StreamReader(resource)) expected = reader.ReadToEnd().Trim();
            string actual = BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "");
            if (!String.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("AI pack mismatch. Use the matching pack or run setup without it.");
            stream.Position = 0;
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
    }

    internal static void Extract(string target, IProgress<int> progress) {
        bool withPack = File.Exists(AddOn);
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
        if (withPack) ExtractPack(root, progress);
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
        void GetPath();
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

    internal static void Shortcut(string directory, Environment.SpecialFolder where) {
        string destination = Environment.GetFolderPath(where, Environment.SpecialFolderOption.Create);
        if (String.IsNullOrEmpty(destination)) throw new IOException("Windows could not locate " + where + ".");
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
    private static readonly Color Lime = Color.FromArgb(193, 251, 80);
    private static readonly Color PanelColor = Color.FromArgb(31, 37, 44);
    private static readonly Color Muted = Color.FromArgb(176, 187, 198);
    private readonly string destination;
    private readonly Label title, status;
    private readonly CheckBox desktop, menu;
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
            Text = text, Left = left, Top = 316, Width = 130, Height = 40,
            BackColor = accent ? Lime : PanelColor, ForeColor = accent ? BackColor : ForeColor,
            FlatStyle = FlatStyle.Flat, Font = new Font("Segoe UI", 10f, FontStyle.Bold), Cursor = Cursors.Hand
        };
        button.FlatAppearance.BorderSize = 0;
        Controls.Add(button);
        return button;
    }

    internal SetupWindow() {
        AutoScaleDimensions = new SizeF(96f, 96f);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(560, 382);
        Text = Setup.Product + " Setup";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Color.FromArgb(15, 18, 22);
        ForeColor = Color.White;
        Font = new Font("Segoe UI", 10f);
        destination = Setup.FreeName(Path.Combine(Environment.GetFolderPath(
            Environment.SpecialFolder.LocalApplicationData), "Programs", Setup.Product), Setup.Version, "");
        Caption("///   RC TRACK STUDIO     " + Setup.Version + "   /   WINDOWS x64", 19, 26, 10f, Lime,
                FontStyle.Bold | FontStyle.Italic);
        title = Caption("Install RC Track Studio", 53, 43, 21f, ForeColor, FontStyle.Bold);
        status = Caption(File.Exists(Setup.AddOn)
            ? "Includes offline RF-DETR and the NVIDIA GPU pack. Allow 6 GB of disk space."
            : "Includes offline RF-DETR for CPU. The NVIDIA GPU pack is optional.", 99, 44,
                         10.5f, Muted, FontStyle.Regular);
        Caption("INSTALL LOCATION", 154, 19, 8.5f, Muted, FontStyle.Bold);
        Caption(destination, 175, 44, 9.5f, ForeColor, FontStyle.Regular);
        desktop = new CheckBox { Text = "Desktop shortcut", Left = 30, Top = 231, Width = 202, Checked = true };
        menu = new CheckBox { Text = "Start menu shortcut", Left = 244, Top = 231, Width = 250, Checked = true };
        var track = new Panel { Left = 30, Top = 285, Width = 500, Height = 4, BackColor = PanelColor };
        fill = new Panel { Dock = DockStyle.Left, Width = 0, BackColor = Lime };
        track.Controls.Add(fill);
        Controls.AddRange(new Control[] { desktop, menu, track });
        primary = ActionButton("Install", 400, true);
        secondary = ActionButton("Cancel", 259, false);
        secondary.Click += (s, e) => Close();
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
        primary.Enabled = secondary.Enabled = desktop.Enabled = menu.Enabled = false;
        title.Text = "Installing RC Track Studio";
        IProgress<int> progress = new Progress<int>(p => {
            if (!running) return;
            fill.Width = fill.Parent.ClientSize.Width * p / 100;
            status.Text = "Unpacking application files    " + p + "%";
        });
        try {
            string stage = Path.Combine(Path.GetDirectoryName(destination), ".stage-" + Guid.NewGuid().ToString("N"));
            await Task.Run(() => {
                Setup.Extract(stage, progress);
                Directory.Move(stage, destination);
            });
            installed = true;
            int failures = 0;
            foreach (var folder in new[] { Environment.SpecialFolder.DesktopDirectory, Environment.SpecialFolder.Programs }) {
                if (!(folder == Environment.SpecialFolder.Programs ? menu.Checked : desktop.Checked)) continue;
                try { Setup.Shortcut(destination, folder); }
                catch (Exception) { failures++; }
            }
            title.Text = "Ready to race";
            status.Text = failures == 0 ? "Installation complete. Open the app to import your first recording."
                : "The app is installed, but Windows could not create all selected shortcuts. Use the folder below.";
            primary.Text = "Open app";
            fill.Width = fill.Parent.ClientSize.Width;
        } catch (Exception e) {
            title.Text = "Installation stopped";
            status.Text = e.Message;
            primary.Visible = false;
        } finally {
            running = false;
            secondary.Text = "Close";
            primary.Enabled = secondary.Enabled = true;
        }
    }
}
