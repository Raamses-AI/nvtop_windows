using System;
using System.Globalization;
using System.Diagnostics;
using System.IO;

namespace VramMonitor
{
    // Data source: nvidia-smi. It ships with the NVIDIA driver and is in PATH
    // (C:\Windows\System32) on any Windows machine with a dGPU - no extra SDK
    // needed. The window refreshes the same numbers nvtop shows on Linux.
    public static class NvSmi
    {
        public sealed class Dev
        {
            public string Index = "GPU ?";
            public string Name = "";
            public string Uuid = "";
            public double UsedMiB = double.NaN;
            public double TotalMiB = double.NaN;
            public double FreeMiB = double.NaN;
            public double UtilPct = double.NaN;   // GPU utilization (instantaneous)
            public double TempC = double.NaN;
        }

        public sealed class Proc
        {
            public int Pid = 0;
            public string Uuid = "";
            public long UsedMiB = 0;
            public string Name = "";
        }

        public sealed class Snapshot
        {
            public System.Collections.Generic.List<Dev> Devs = new System.Collections.Generic.List<Dev>();
            public System.Collections.Generic.List<Proc> Procs = new System.Collections.Generic.List<Proc>();
            public string Error = "";
        }

        // Field order we ask nvidia-smi for; the free-form text field (name /
        // process_name) goes LAST so a comma inside it cannot break parsing.
        private const string DeviceFields = "index,uuid,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu,name";
        private const string ProcessFields = "pid,gpu_uuid,used_memory,process_name";

        public static string Probe()
        {
            if (!string.IsNullOrEmpty(App.ExeOverride)) return App.ExeOverride; // validated on first query
            foreach (var cand in new[] { "nvidia-smi", @"C:\Windows\System32\nvidia-smi.exe" })
            {
                try { Run(cand, new[] { "--version" }); return cand; }
                catch (Exception) { /* try next candidate */ }
            }
            return null;
        }

        public static Snapshot Query(string exe)
        {
            var q = new Snapshot();
            try
            {
                var devCsv = Run(exe, new[] { "--query-gpu=" + DeviceFields, "--format=csv,noheader,nounits" });
                foreach (var raw in devCsv.Split('\n'))
                {
                    var line = raw.Trim();
                    if (line.Length == 0) continue;
                    var f = line.Split(new[] { ',' }, 8);
                    if (f.Length < 8) continue;
                    var d = new Dev();
                    d.Index = f[0].Trim();
                    if (!d.Index.StartsWith("GPU")) d.Index = "GPU " + d.Index;   // nounits prints bare "0"
                    d.Uuid = f[1].Trim();
                    d.UsedMiB = Num(f[2]);
                    d.TotalMiB = Num(f[3]);
                    d.FreeMiB = Num(f[4]);
                    d.UtilPct = Num(f[5]);
                    d.TempC = Num(f[6]);
                    d.Name = f[7].Trim();
                    q.Devs.Add(d);
                }

                var procCsv = Run(exe, new[] { "--query-compute-apps=" + ProcessFields, "--format=csv,noheader,nounits" });
                foreach (var raw in procCsv.Split('\n'))
                {
                    var line = raw.Trim();
                    if (line.Length == 0) continue;
                    var f = line.Split(new[] { ',' }, 4);
                    if (f.Length < 4) continue;
                    if (!int.TryParse(f[0].Trim(), out var pid)) continue;
                    var p = new Proc();
                    p.Pid = pid;
                    p.Uuid = f[1].Trim();
                    p.UsedMiB = (long)Num(f[2]);
                    var name = f[3].Trim();
                    var fn = Path.GetFileName(name);
                    p.Name = fn.Length > 0 ? fn : name;
                    q.Procs.Add(p);
                }
            }
            catch (Exception ex)
            {
                q.Error = ex.Message;
            }
            return q;
        }

        private static double Num(string s)
        {
            s = s.Trim().TrimStart('[').TrimEnd(']').Trim();
            double v;
            if (double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v)) return v;
            return double.NaN; // "Not Supported" etc.
        }

        // Pass args via ArgumentList: on Windows, a single string with spaces
        // is handed to the child as ONE quoted argument, which breaks the
        // two-flag query lines. Arrays are unambiguous on every OS.
        private static string Run(string exe, string[] args)
        {
            var psi = new ProcessStartInfo(exe);
            foreach (var a in args) psi.ArgumentList.Add(a);
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.UseShellExecute = false;
            var p = Process.Start(psi);
            var stdout = p.StandardOutput.ReadToEnd();
            var stderr = p.StandardError.ReadToEnd();
            p.WaitForExit();
            if (p.ExitCode != 0)
                throw new Exception("nvidia-smi exit " + p.ExitCode +
                    (stderr.Trim().Length > 0 ? ": " + stderr.Trim() : ""));
            return stdout;
        }
    }
}
