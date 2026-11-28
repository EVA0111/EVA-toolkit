// EVA updater.exe - the window that installs an update, like the updater of any Windows app.
// EVA toolkit starts it (detached) and closes; this window waits for it to end, downloads the release zip (a few MB for a code
// update, the full zip otherwise), unpacks it, copies the files over the app folder (add and replace only: settings, runtime\python,
// engines\, temp\ and your own filters stay) and starts EVA toolkit again. Cancel (before the install step) or an error starts the
// old version again. Built by tools\build_portable.py with the C# compiler that comes with Windows (.NET Framework 4).
//   EVA updater.exe --pid N --dir "<app folder>" --url URL --size BYTES --zip NAME --version v0.4 --exe "EVA toolkit.exe"
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Threading;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("EVA updater")]
[assembly: System.Reflection.AssemblyProduct("EVA toolkit")]
[assembly: System.Reflection.AssemblyVersion("0.3.0.0")]
[assembly: System.Reflection.AssemblyFileVersion("0.3.0.0")]

class CancelledException : Exception { }

class UpdaterForm : Form
{
    string pid = "", dir = "", url = "", zipName = "update.zip", version = "", exe = "EVA toolkit.exe";
    long size;
    bool noStart;                                              // --nostart 1: for tests, nothing is started at the end
    volatile bool cancel;
    volatile bool canCancel = true;
    double frac;
    bool marquee, failed, done;
    int tick;
    Label title, status, pct;
    Panel bar;
    Button button;
    System.Windows.Forms.Timer anim;
    string up, log;

    [System.Runtime.InteropServices.DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);
    protected override void OnHandleCreated(EventArgs e)       // a dark title bar to match the window (Windows 10 1809+ / 11)
    {
        base.OnHandleCreated(e);
        try
        {
            int on = 1, cap = 0x001C1715, txt = 0x00EEE9E2;
            if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4);
            DwmSetWindowAttribute(Handle, 35, ref cap, 4);       // caption colour (Windows 11)
            DwmSetWindowAttribute(Handle, 36, ref txt, 4);
        }
        catch { }
    }

    static Color Bg = Color.FromArgb(21, 23, 28), Fg = Color.FromArgb(226, 229, 238), Dim = Color.FromArgb(140, 148, 170),
                 Accent = Color.FromArgb(91, 107, 255), Track = Color.FromArgb(40, 44, 58);

    public UpdaterForm(string[] a)
    {
        for (int i = 0; i + 1 < a.Length; i += 2)
        {
            switch (a[i])
            {
                case "--pid": pid = a[i + 1]; break;
                case "--dir": dir = a[i + 1]; break;
                case "--url": url = a[i + 1]; break;
                case "--size": long.TryParse(a[i + 1], out size); break;
                case "--zip": zipName = a[i + 1]; break;
                case "--version": version = a[i + 1]; break;
                case "--exe": exe = a[i + 1]; break;
                case "--nostart": noStart = true; break;
            }
        }
        up = Path.Combine(dir, "update");
        log = Path.Combine(up, "updater.log");

        Text = "EVA toolkit update";
        ClientSize = new Size(480, 190);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false; MinimizeBox = true;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Bg; ForeColor = Fg;
        Font = new Font("Segoe UI", 9.5f);
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }
        DoubleBuffered = true;

        title = new Label { Left = 22, Top = 18, Width = 436, Height = 26, Font = new Font("Segoe UI", 13f, FontStyle.Bold), Text = "Updating EVA toolkit" + (version.Length > 0 ? " to " + version : "") };
        status = new Label { Left = 22, Top = 54, Width = 436, Height = 22, ForeColor = Dim, Text = "Starting…" };
        bar = new Panel { Left = 22, Top = 86, Width = 436, Height = 12, BackColor = Track };
        bar.Paint += PaintBar;
        pct = new Label { Left = 22, Top = 106, Width = 436, Height = 20, ForeColor = Dim, Text = "" };
        button = new Button { Left = 358, Top = 142, Width = 100, Height = 30, Text = "Cancel", FlatStyle = FlatStyle.Flat, BackColor = Color.FromArgb(34, 38, 50), ForeColor = Fg };
        button.FlatAppearance.BorderColor = Color.FromArgb(70, 76, 96);
        button.Click += delegate { OnButton(); };
        Controls.AddRange(new Control[] { title, status, bar, pct, button });
        anim = new System.Windows.Forms.Timer { Interval = 40 };
        anim.Tick += delegate { tick++; bar.Invalidate(); };
        anim.Start();
        Shown += delegate { new Thread(Run) { IsBackground = true }.Start(); };
        FormClosing += delegate (object s, FormClosingEventArgs e) { Log("window closing: " + e.CloseReason + (done ? " (done)" : failed ? " (failed)" : canCancel ? " -> cancel" : " (refused: installing)")); if (!done && !failed && !canCancel) e.Cancel = true; else if (!done && !failed) cancel = true; };
    }

    void PaintBar(object s, PaintEventArgs e)
    {
        var g = e.Graphics; g.Clear(Track);
        using (var b = new SolidBrush(Accent))
        {
            if (marquee) { int w = 120, x = (tick * 6) % (bar.Width + w) - w; g.FillRectangle(b, x, 0, w, bar.Height); }
            else g.FillRectangle(b, 0, 0, (int)(bar.Width * Math.Max(0, Math.Min(1, frac))), bar.Height);
        }
    }

    void Ui(Action a) { try { if (IsHandleCreated) BeginInvoke(a); } catch { } }
    void Set(string text, double f, bool mq, string right)
    {
        Ui(delegate { status.Text = text; frac = f; marquee = mq; pct.Text = right ?? ""; bar.Invalidate(); });
    }
    void Log(string line) { try { Directory.CreateDirectory(up); File.AppendAllText(log, DateTime.Now.ToString("HH:mm:ss ") + line + "\r\n"); } catch { } }
    static string Mb(long n) { return (n / 1048576.0).ToString(n > 10485760 ? "0" : "0.0") + " MB"; }

    void OnButton()
    {
        if (failed || done) { StartApp(); Close(); return; }
        if (canCancel) { cancel = true; button.Enabled = false; status.Text = "Cancelling…"; }
    }

    void StartApp()
    {
        if (noStart) return;
        try
        {
            var p = Path.Combine(dir, exe);
            if (!File.Exists(p)) p = Path.Combine(dir, "EVA toolkit.exe");
            if (File.Exists(p)) Process.Start(new ProcessStartInfo(p) { WorkingDirectory = dir, UseShellExecute = false });
        }
        catch (Exception e) { Log("start failed: " + e.Message); }
    }

    void Check() { if (cancel) throw new CancelledException(); }

    void Run()
    {
        try
        {
            Log("update to " + version + " from " + url);
            // 1. EVA toolkit closes
            Set("Waiting for EVA toolkit to close…", 0, true, "");
            int n; if (int.TryParse(pid, out n) && n > 0)
            {
                try { using (var p = Process.GetProcessById(n)) { for (int i = 0; i < 120 && !p.HasExited; i++) { Check(); Thread.Sleep(500); } } } catch (ArgumentException) { }
            }
            Thread.Sleep(1000);
            Directory.CreateDirectory(up);
            // 2. download
            string zip = Path.Combine(up, zipName);
            if (!(File.Exists(zip) && new FileInfo(zip).Length == size))
            {
                ServicePointManager.SecurityProtocol = (SecurityProtocolType)3072 | (SecurityProtocolType)768;
                var req = (HttpWebRequest)WebRequest.Create(url);
                req.UserAgent = "EVAtoolkit-updater"; req.AllowAutoRedirect = true; req.Timeout = 30000; req.ReadWriteTimeout = 30000;
                string part = zip + ".part";
                using (var res = (HttpWebResponse)req.GetResponse())
                using (var input = res.GetResponseStream())
                using (var output = File.Create(part))
                {
                    long total = res.ContentLength > 0 ? res.ContentLength : size, got = 0; var buf = new byte[1 << 16]; int r;
                    var sw = Stopwatch.StartNew(); long lastUi = 0;
                    while ((r = input.Read(buf, 0, buf.Length)) > 0)
                    {
                        Check(); output.Write(buf, 0, r); got += r;
                        if (sw.ElapsedMilliseconds - lastUi > 80)
                        {
                            lastUi = sw.ElapsedMilliseconds;
                            double f = total > 0 ? (double)got / total : 0;
                            Set("Downloading " + (version.Length > 0 ? version : "the update") + "…", 0.6 * f, false,
                                Mb(got) + (total > 0 ? " of " + Mb(total) + "  (" + (int)(100 * f) + " %)" : ""));
                        }
                    }
                }
                if (File.Exists(zip)) File.Delete(zip);
                File.Move(part, zip);
            }
            Check();
            // 3. unpack
            string staged = Path.Combine(up, "staged");
            if (Directory.Exists(staged)) Directory.Delete(staged, true);
            Directory.CreateDirectory(staged);
            using (var z = ZipFile.OpenRead(zip))
            {
                int count = z.Entries.Count, i = 0;
                foreach (var en in z.Entries)
                {
                    Check();
                    string target = Path.GetFullPath(Path.Combine(staged, en.FullName.Replace('/', '\\')));
                    if (!target.StartsWith(Path.GetFullPath(staged), StringComparison.OrdinalIgnoreCase)) continue;       // never outside the folder
                    if (en.FullName.EndsWith("/")) Directory.CreateDirectory(target);
                    else { Directory.CreateDirectory(Path.GetDirectoryName(target)); en.ExtractToFile(target, true); }
                    i++;
                    if (i % 20 == 0 || i == count) Set("Unpacking…", 0.6 + 0.2 * i / Math.Max(1, count), false, i + " of " + count + " files");
                }
            }
            string root = FindRoot(staged, 0);
            if (root == null) throw new Exception("The downloaded zip does not contain the app (app\\ and core\\).");
            Check();
            // 4. install: from here on there is no way back
            canCancel = false; Ui(delegate { button.Enabled = false; });
            var files = new List<string>(Directory.GetFiles(root, "*", SearchOption.AllDirectories));
            string self = Application.ExecutablePath;
            for (int i = 0; i < files.Count; i++)
            {
                string rel = files[i].Substring(root.Length).TrimStart('\\');
                string dest = Path.Combine(dir, rel);
                if (string.Equals(Path.GetFullPath(dest), self, StringComparison.OrdinalIgnoreCase)) dest = Path.Combine(Path.GetDirectoryName(self), "EVA updater.new.exe");   // not over itself: the app swaps it in at its next start
                Directory.CreateDirectory(Path.GetDirectoryName(dest));
                for (int tryNo = 0; ; tryNo++)
                {
                    try { File.Copy(files[i], dest, true); break; }
                    catch (IOException) { if (tryNo >= 20) throw; Thread.Sleep(1000); }               // files the closing app still holds
                    catch (UnauthorizedAccessException) { if (tryNo >= 20) throw; Thread.Sleep(1000); }
                }
                if (i % 10 == 0 || i == files.Count - 1) Set("Installing…", 0.8 + 0.2 * (i + 1) / files.Count, false, (i + 1) + " of " + files.Count + " files");
            }
            try { Directory.Delete(staged, true); } catch { }
            try { foreach (var f in Directory.GetFiles(up, "*.zip")) File.Delete(f); } catch { }
            Log("done");
            Set("Done. Starting EVA toolkit…", 1, false, "");
            done = true;
            StartApp();
            Thread.Sleep(900);
            Ui(delegate { Close(); });
        }
        catch (CancelledException)
        {
            Log("cancelled");
            try { var part = Path.Combine(up, zipName + ".part"); if (File.Exists(part)) File.Delete(part); } catch { }
            Set("Cancelled. Starting the old version…", 0, false, "");
            done = true; StartApp(); Thread.Sleep(700); Ui(delegate { Close(); });
        }
        catch (Exception e)
        {
            Log("failed: " + e);
            failed = true; canCancel = false;
            Ui(delegate
            {
                status.ForeColor = Color.FromArgb(255, 120, 120); status.Height = 48;
                status.Text = "The update could not be installed: " + e.Message;
                bar.Top = 110; pct.Top = 124; pct.Height = 40; pct.Width = 330; pct.Text = "Details: " + log; marquee = false; frac = 0; bar.Invalidate();
                ClientSize = new Size(480, 216); button.Top = 168;
                button.Enabled = true; button.Text = "Start EVA toolkit"; button.Width = 140; button.Left = 318;
            });
        }
    }

    static string FindRoot(string d, int depth)
    {
        if (File.Exists(Path.Combine(d, "app", "package.json")) && Directory.Exists(Path.Combine(d, "core"))) return d;
        if (depth > 3) return null;
        foreach (var s in Directory.GetDirectories(d)) { var r = FindRoot(s, depth + 1); if (r != null) return r; }
        return null;
    }
}

static class Program
{
    [STAThread]
    static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new UpdaterForm(args));
    }
}
