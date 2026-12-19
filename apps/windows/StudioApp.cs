// Native x64 desktop host. The private analysis worker lives only as long as this window.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

[assembly: AssemblyTitle("RC Track Studio")]
[assembly: AssemblyDescription("Mini-Z video and lap telemetry")]
[assembly: AssemblyProduct("RC Track Studio")]
[assembly: AssemblyVersion("0.4.16.0")]
[assembly: AssemblyFileVersion("0.4.16.0")]

internal sealed class StudioWindow : Form {
    const string AppName = "RC Track Studio";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string State = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), AppName);
    static readonly string Library = File.Exists(Path.Combine(Root, "portable.flag")) ?
        Path.Combine(Root,"Library") : Path.Combine(State,"Library");
    readonly Label status = new Label();
    readonly WebView2 web = new WebView2();
    readonly object logLock = new object();
    Process worker;
    Uri origin;
    string token;
    bool leaving, inFull;
    FormWindowState oldState;
    Rectangle oldBounds;
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr window,int attribute,ref int value,int size);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr window,int command);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr window);

    [STAThread]
    static void Main() {
        bool acquired;
        using(var single = new Mutex(true, @"Local\RCTrackStudio.App.0_3", out acquired)) {
            if (!acquired) {
                int me=Process.GetCurrentProcess().Id;
                foreach(var p in Process.GetProcessesByName(Process.GetCurrentProcess().ProcessName)) {
                    if(p.Id==me || p.MainWindowHandle==IntPtr.Zero || p.MainWindowTitle!=AppName) continue;
                    if(IsIconic(p.MainWindowHandle)) ShowWindow(p.MainWindowHandle,9);
                    SetForegroundWindow(p.MainWindowHandle); break;
                }
                return;
            }
            try {
                try { SetProcessDpiAwarenessContext(new IntPtr(-4)); } catch(EntryPointNotFoundException) {}
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Directory.CreateDirectory(State);
                Directory.CreateDirectory(Library);
                using(var form = new StudioWindow()) Application.Run(form);
            } catch(Exception ex) {
                MessageBox.Show(ex.Message,AppName,MessageBoxButtons.OK,MessageBoxIcon.Error);
            } finally { single.ReleaseMutex(); }
        }
    }

    StudioWindow() {
        Text=AppName;
        BackColor=Color.FromArgb(20,20,20);
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        StartPosition=FormStartPosition.CenterScreen;
        MinimumSize=new Size(680,500);
        Size=new Size(1480,1000);
        WindowState=FormWindowState.Maximized;
        status.Dock=DockStyle.Fill;
        status.ForeColor=Color.FromArgb(236,236,232);
        status.TextAlign=ContentAlignment.MiddleCenter;
        status.Font=new Font("Segoe UI",17,FontStyle.Bold);
        status.Text="RC  TRACK  STUDIO\r\n\r\nStarting local analysis…";
        Controls.Add(status);
        web.DefaultBackgroundColor=BackColor;
        web.Dock=DockStyle.Fill;
        Controls.Add(web);
        status.BringToFront();
        Shown+=Start;
        FormClosing+=ClosingWindow;
        FormClosed+=delegate { Stop(); };
    }

    void Log(string message) {
        if (String.IsNullOrWhiteSpace(message)) return;
        lock(logLock) {
            try {
                string path=Path.Combine(State,"startup.log");
                File.AppendAllText(path, DateTime.Now.ToString("s")+" "+message+Environment.NewLine);
            } catch(IOException) {} catch(UnauthorizedAccessException) {}
        }
    }

    async void Start(object sender,EventArgs args) {
        try {
            int dark=1;
            DwmSetWindowAttribute(Handle,20,ref dark,4);
            string py=Path.Combine(Root,"python","python.exe");
            string script=Path.Combine(Root,"app","entry.py");
            var start = new ProcessStartInfo(py, "-I -B -X utf8 \""+script+"\"") {
                UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=Root,
                RedirectStandardOutput=true,RedirectStandardError=true,RedirectStandardInput=true
            };
            start.EnvironmentVariables["RC_STUDIO_DATA"]=Library;
            start.EnvironmentVariables["PATH"]=Path.GetDirectoryName(py)+";"+Environment.SystemDirectory;
            worker=new Process {StartInfo=start};
            worker.ErrorDataReceived+=delegate(object s,DataReceivedEventArgs e){ Log(e.Data); };
            if(!worker.Start()) throw new Exception("The analysis process could not start.");
            worker.BeginErrorReadLine();
            var ready=worker.StandardOutput.ReadLineAsync();
            if(await Task.WhenAny(ready,Task.Delay(60000))!=ready) throw new TimeoutException("Analysis startup took too long.");
            if(leaving) return;
            string[] parts=(await ready ?? "").Split(' ');
            int port;
            if(parts.Length!=3 || parts[0]!="READY" || !Int32.TryParse(parts[1],out port) || parts[2].Length!=64)
                throw new Exception("The analysis engine could not load.");
            origin=new Uri("http://127.0.0.1:"+port+"/");
            token=parts[2];
            worker.Exited+=delegate {
                if(!leaving && IsHandleCreated) BeginInvoke((Action)delegate {
                    if(!leaving) ShowFailure("Analysis stopped unexpectedly. Reopen the app to continue.");
                });
            };
            worker.EnableRaisingEvents=true;
            var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(State,"WebView"),null);
            if(leaving) return;
            await web.EnsureCoreWebView2Async(env);
            if(leaving) return;
            var core=web.CoreWebView2;
            core.Settings.IsStatusBarEnabled=false;
            core.Settings.AreDevToolsEnabled=false;
            core.Settings.AreDefaultContextMenusEnabled=false;
            core.Settings.IsZoomControlEnabled=true;
            core.Settings.IsPasswordAutosaveEnabled=false;
            core.Settings.IsGeneralAutofillEnabled=false;
            var cookie=core.CookieManager.CreateCookie("rc_window",token,origin.Host,"/");
            cookie.IsHttpOnly=true;
            cookie.SameSite=CoreWebView2CookieSameSiteKind.Strict;
            core.CookieManager.AddOrUpdateCookie(cookie);
            core.NavigationStarting+=delegate(object o,CoreWebView2NavigationStartingEventArgs e) {
                Uri target;
                if(!Uri.TryCreate(e.Uri,UriKind.Absolute,out target) || (target.GetLeftPart(UriPartial.Authority)!=origin.GetLeftPart(UriPartial.Authority)
                        && !e.Uri.StartsWith("blob:"+origin.AbsoluteUri,StringComparison.Ordinal))) e.Cancel=true;
            };
            core.NewWindowRequested+=delegate(object o,CoreWebView2NewWindowRequestedEventArgs e) {e.Handled=true;};
            core.PermissionRequested+=delegate(object o,CoreWebView2PermissionRequestedEventArgs e){e.State=CoreWebView2PermissionState.Deny;};
            core.ContainsFullScreenElementChanged+=delegate { FullScreen(core.ContainsFullScreenElement); };
            core.NavigationCompleted+=delegate(object o,CoreWebView2NavigationCompletedEventArgs e){
                if (e.IsSuccess && e.HttpStatusCode==200) {
                    if (status.Visible) Task.Run(() => Upgrade.Retry(Root, Log));
                    status.Visible=false;
                    web.Focus();
                }
                else if(!leaving && status.Visible) ShowFailure("Could not load the workspace ("+e.HttpStatusCode+").");
            };
            // The previous installation may have cached its document at this origin.
            core.Navigate(origin.AbsoluteUri + "?build=" + Assembly.GetExecutingAssembly().GetName().Version);
        } catch(WebView2RuntimeNotFoundException) {
            ShowFailure("Install the Microsoft Edge WebView2 Evergreen Runtime for x64, then reopen RC Track Studio.");
        } catch(Exception ex) {
            if(!leaving) {Log(ex.ToString()); ShowFailure(ex.Message);}
        }
    }

    void ShowFailure(string message) {
        Log(message);
        status.Visible=true;
        status.BringToFront();
        status.ForeColor=Color.White;
        status.Text=message+"\r\n\r\nLog file\r\n"+Path.Combine(State,"startup.log");
    }

    void FullScreen(bool full) {
        if(inFull==full) return;
        inFull=full;
        if(full) {
            var screen=Screen.FromControl(this);
            oldState=WindowState;
            oldBounds=WindowState==FormWindowState.Normal ? Bounds : RestoreBounds;
            WindowState=FormWindowState.Normal;
            FormBorderStyle=FormBorderStyle.None;
            Bounds=screen.Bounds;
        } else {
            FormBorderStyle=FormBorderStyle.Sizable;
            Bounds=oldBounds;
            WindowState=oldState;
        }
    }

    bool HasActivity(string endpoint, string idle, bool fallback) {
        if(origin==null || worker==null || worker.HasExited) return false;
        try {
            var request=(HttpWebRequest)WebRequest.Create(new Uri(origin,endpoint));
            request.Proxy=null;
            request.Timeout=1200;
            request.ReadWriteTimeout=1200;
            request.CookieContainer=new CookieContainer();
            request.CookieContainer.Add(origin,new Cookie("rc_window",token,"/"));
            using(var r=request.GetResponse())
            using(var reader=new StreamReader(r.GetResponseStream())) return reader.ReadToEnd().Trim()!=idle;
        } catch(WebException) { return fallback; }
    }

    void ClosingWindow(object sender,FormClosingEventArgs args) {
        if(leaving || args.CloseReason!=CloseReason.UserClosing) return;
        if(HasActivity("api/live", "{\"state\":\"off\"}", false)) {
            MessageBox.Show(this,
                "Save or discard the live recording before closing Studio.\r\n请先保存或放弃实时录像，再关闭应用。",
                AppName,MessageBoxButtons.OK,MessageBoxIcon.Information);
            args.Cancel=true;return;
        }
        if(HasActivity("api/jobs", "[]", !status.Visible) &&
            MessageBox.Show(this,"A tracking job may still be running. Cancel it and close Studio?",
                AppName,MessageBoxButtons.YesNo,MessageBoxIcon.Question,MessageBoxDefaultButton.Button2)!=DialogResult.Yes){
            args.Cancel=true;return;
        }
        leaving=true;
    }
    void Stop() {
        if(worker==null) return;
        try {
            if(!worker.HasExited) {
                worker.StandardInput.Close();
                if(!worker.WaitForExit(10000) && !worker.HasExited) worker.Kill();
            }
        } catch(Exception ex) {Log(ex.Message);}
        finally {worker.Dispose();}
    }
}
