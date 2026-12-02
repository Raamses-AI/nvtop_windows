using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Threading;
using VramMonitor;

// Terminal twin of the WPF VramMonitor: same NvSmi.cs data source, same
// nvtop semantics (memory bar green/yellow/red at 75/90%, rolling history
// sparklines, utilization line, process list). Runs on any OS with nvidia-smi.
namespace VramMonitor.Tui
{
    public static class Program
    {
        static readonly CultureInfo CI = CultureInfo.InvariantCulture;
        static readonly string ESC = "\u001b";
        static readonly string RST = ESC + "[0m";
        static readonly string BOLD = ESC + "[1m";

        static string Rgb(byte r, byte g, byte b) { return ESC + "[38;2;" + r + ";" + g + ";" + b + "m"; }
        static string For(double frac)
        {
            if (frac < 0.75) return Rgb(62, 191, 124);   // green
            if (frac < 0.90) return Rgb(226, 183, 56);   // yellow
            return Rgb(226, 87, 76);                     // red
        }
        static readonly string CYAN = Rgb(86, 184, 224);
        static readonly string DIM = Rgb(95, 113, 131);

        // 8-level block sparkline (nvtop's one-row braille plots).
        static readonly char[] LV = { '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█' };
        static char Spark(double v)
        {
            if (double.IsNaN(v)) return ' ';
            int i = (int)Math.Round(Clamp01(v) * 7);
            return LV[i == 0 ? 0 : i];
        }
        static string SparkLine(List<double> hist, string color)
        {
            var sb = new StringBuilder(color);
            foreach (var v in hist) sb.Append(Spark(v));
            return sb.ToString() + RST;
        }

        static double Clamp01(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
        static string MiB(double v) { return double.IsNaN(v) ? "?" : string.Format(CI, "{0:N0}", v); }
        static string Pct(double v) { return double.IsNaN(v) ? "?" : string.Format(CI, "{0:0}", v) + "%"; }

        static void Main()
        {
            string exe = NvSmi.Probe();
            if (string.IsNullOrEmpty(exe))
            {
                Console.Error.WriteLine("nvidia-smi not found - this is the whole data source; aborting.");
                return;
            }

            var memH = new Dictionary<string, List<double>>();   // frac of VRAM used, per GPU uuid
            var utilH = new Dictionary<string, List<double>>();  // util / 100
            var totals = new Dictionary<string, double>();

            Console.Out.Write(ESC + "[?25l"); // hide cursor
            try
            {
                while (true)
                {
                    var q = NvSmi.Query(exe);
                    Console.Out.Write(Render(q, memH, utilH, totals));
                    Console.Out.Flush();
                    Thread.Sleep(App.IntervalMs);
                }
            }
            finally
            {
                Console.Out.Write(ESC + "[?25h"); // show cursor again
            }
        }

        static string Render(NvSmi.Snapshot q, Dictionary<string, List<double>> memH,
                             Dictionary<string, List<double>> utilH, Dictionary<string, double> totals)
        {
            int w = 80;
            try { w = Console.WindowWidth; } catch (Exception) { }
            if (w < 48) w = 48;
            int sparkW = Math.Max(20, Math.Min(w - 8, 72));
            int barW = Math.Max(12, Math.Min(w - 34, 44));

            var sb = new StringBuilder(ESC + "[2J" + ESC + "[H");
            sb.Append(BOLD).Append("VRAM MONITOR (nvtop-style terminal edition)").Append(RST)
               .Append(DIM).Append("   live via nvidia-smi   Ctrl-C to quit").Append(RST)
               .Append("\n\n");

            if (q.Error.Length > 0)
            {
                sb.Append(For(1)).Append("query failed: ").Append(q.Error).Append(RST).Append("\n\n");
            }

            foreach (var d in q.Devs)
            {
                if (!memH.ContainsKey(d.Uuid)) memH[d.Uuid] = new List<double>();
                if (!utilH.ContainsKey(d.Uuid)) utilH[d.Uuid] = new List<double>();

                double frac = double.IsNaN(d.UsedMiB) || d.TotalMiB <= 0 ? double.NaN : d.UsedMiB / d.TotalMiB;
                if (!double.IsNaN(frac))
                {
                    memH[d.Uuid].Add(frac);
                    while (memH[d.Uuid].Count > App.MaxPoints) memH[d.Uuid].RemoveAt(0);
                }
                if (!double.IsNaN(d.UtilPct))
                {
                    utilH[d.Uuid].Add(d.UtilPct / 100.0);
                    while (utilH[d.Uuid].Count > App.MaxPoints) utilH[d.Uuid].RemoveAt(0);
                }
                if (d.TotalMiB > 0) totals[d.Uuid] = d.TotalMiB;

                // header line, nvtop-style
                sb.Append(BOLD).Append(d.Index).Append("  ").Append(d.Name).Append(RST).Append('\n');

                // live memory bar + stats
                double f = double.IsNaN(frac) ? 0 : frac;
                int fill = (int)Math.Round(f * barW);
                sb.Append('[').Append(For(f)).Append(NBars(fill, barW)).Append(RST)
                   .Append("] ").Append(MiB(d.UsedMiB)).Append('/').Append(MiB(d.TotalMiB)).Append(" MiB  ")
                   .Append(For(f)).Append(Pct(f * 100)).Append(RST)
                   .Append("  util ").Append(double.IsNaN(d.UtilPct) ? "?" : string.Format(CI, "{0:0}%", d.UtilPct))
                   .Append("  temp ").Append(double.IsNaN(d.TempC) ? "?" : string.Format(CI, "{0:0}C", d.TempC))
                   .Append('\n');

                // rolling history (sparklines)
                sb.Append("vram ").Append(SparkLine(memH[d.Uuid], For(f))).Append('\n');
                sb.Append("util ").Append(SparkLine(utilH[d.Uuid], CYAN)).Append('\n');

                // processes holding this GPU's VRAM
                var procs = new List<NvSmi.Proc>();
                foreach (var p in q.Procs) if (p.Uuid == d.Uuid) procs.Add(p);
                procs.Sort(new Comparison<NvSmi.Proc>(delegate (NvSmi.Proc a, NvSmi.Proc b) { return b.UsedMiB.CompareTo(a.UsedMiB); }));
                if (procs.Count == 0)
                    sb.Append(DIM).Append("  (no processes on this GPU)").Append(RST).Append('\n');
                else
                    foreach (var p in procs)
                        sb.Append("  pid ").Append(p.Pid.ToString().PadLeft(6)).Append("  ").Append(p.Name)
                           .Append("  ").Append(MiB((double)p.UsedMiB)).Append(" MiB\n");

                sb.Append('\n');
            }

            sb.Append(DIM).Append(string.Format(CI, "{0} GPUs   poll {1} ms   history {2} pts", q.Devs.Count, App.IntervalMs, App.MaxPoints)).Append(RST).Append('\n');
            return sb.ToString();
        }

        static string NBars(int filled, int width)
        {
            var sb = new StringBuilder();
            for (int i = 0; i < filled; i++) sb.Append('█');
            for (int i = filled; i < width; i++) sb.Append('░');
            return sb.ToString();
        }
    }
}
