using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace VramMonitor
{
    // One GPU: header line + rolling memory graph + utilization line + top processes.
    public partial class GPUPanelView : UserControl
    {
        public string Uuid = "";
        public string IndexLabel = "GPU ?";
        public string DevName = "";

        private readonly List<double> _mem = new List<double>();    // MiB used history
        private readonly List<double> _util = new List<double>();   // GPU utilization % history
        private double _total = 0, _used = double.NaN, _utilCur = double.NaN, _temp = double.NaN;
        private double _memW = 0, _memH = 0, _utilW = 0, _utilH = 0;
        private bool _memOk = false;
        private readonly CultureInfo CI = CultureInfo.InvariantCulture;

        public GPUPanelView()
        {
            InitializeComponent();
            MemGraph.SizeChanged += OnMemResize;
            UtilGraph.SizeChanged += OnUtilResize;
        }

        private void OnMemResize(object s, SizeChangedEventArgs e)
        {
            _memW = e.NewSize.Width; _memH = e.NewSize.Height; RenderMem();
        }

        private void OnUtilResize(object s, SizeChangedEventArgs e)
        {
            _utilW = e.NewSize.Width; _utilH = e.NewSize.Height; RenderUtil();
        }

        public void Update(NvSmi.Dev d, IReadOnlyList<NvSmi.Proc> procs)
        {
            Uuid = d.Uuid; IndexLabel = d.Index; DevName = d.Name;
            _used = d.UsedMiB; _total = d.TotalMiB; _utilCur = d.UtilPct; _temp = d.TempC;
            _memOk = !double.IsNaN(_used) && !double.IsNaN(_total) && _total > 0;
            if (_memOk)
            {
                _mem.Add(_used);
                _util.Add(double.IsNaN(_utilCur) ? 0 : _utilCur);
                while (_mem.Count > App.MaxPoints) { _mem.RemoveAt(0); _util.RemoveAt(0); }
            }
            RenderHeader(procs);
            RenderMem();
            RenderUtil();
            RenderProcs(procs);
        }

        private void RenderHeader(IReadOnlyList<NvSmi.Proc> procs)
        {
            DevTitle.Text = IndexLabel + ": " + DevName;
            double frac = _memOk ? Clamp01(_used / _total) : 0;
            int filled = (int)Math.Round(frac * 26);
            MemBar.Text = new string('\u2588', filled) + new string('\u2591', 26 - filled);
            MemBar.Foreground = Palette.For(frac);

            var sb = new StringBuilder();
            if (_memOk) sb.Append(string.Format(CI, "{0:N0}/{1:N0} MiB  mem {2:0}%  ", _used, _total, frac * 100));
            else sb.Append("driver reports no VRAM usage for this GPU  ");
            sb.Append(Stat("util", _utilCur, "%"));
            sb.Append("  ");
            sb.Append(Stat("temp", _temp, "C"));
            StatLine.Text = sb.ToString();
        }

        private void RenderMem()
        {
            double w = _memW, h = _memH;
            int n = _mem.Count;
            if (!_memOk || w < 20 || h < 20 || n == 0)
            {
                MemGridPath.Data = null; MemAreaPath.Data = null;
                MemLinePath.Data = null; MemMarker.Data = null;
                MemTopLbl.Text = ""; MemMidLbl.Text = ""; MemZeroLbl.Text = "";
                MemTimeLeftLbl.Text = ""; MemTimeRightLbl.Text = "";
                return;
            }

            double dx = w / Math.Max(1, App.MaxPoints - 1);
            double frac = Clamp01(_used / _total);

            var grid = new StringBuilder();
            double intervalSec = App.IntervalMs / 1000.0;
            int step = Math.Max(1, (int)Math.Round(15 / intervalSec));   // vertical line every 15 s
            for (int s = step; s < App.MaxPoints; s += step)
            {
                double x = w - s * dx;
                if (x < 1) break;
                grid.Append(ML(x, 0, x, h));
            }
            for (double f = 0.25; f < 0.99; f += 0.25) grid.Append(ML(0, h - f * h, w, h - f * h));

            var coords = new StringBuilder();
            double firstX = 0, lastX = 0, lastY = 0;
            for (int i = 0; i < n; i++)
            {
                double x = w - (n - 1 - i) * dx;
                double v = Clamp01(_mem[i] / _total);
                double y = h - v * (h - 2) - 1;
                coords.Append(string.Format(CI, " {0:0.#},{1:0.#}", x, y));
                if (i == 0) firstX = x;
                lastX = x; lastY = y;
            }

            MemGridPath.Data = G(grid.ToString());
            MemLinePath.Data = G("M" + coords.ToString());
            MemLinePath.Stroke = Palette.For(frac);
            MemAreaPath.Data = G("M" + xy(firstX, h) + " L" + coords.ToString() + " L" + xy(lastX, h) + " Z");
            MemAreaPath.Fill = Palette.FillFor(frac);
            MemMarker.Data = G("M" + xy(lastX - 2.5, lastY - 2.5) + " l5,0 l0,5 l-5,0 Z");
            MemMarker.Fill = Palette.For(frac);

            MemTopLbl.Text = Fmt(_total);
            Canvas.SetLeft(MemTopLbl, 0); Canvas.SetTop(MemTopLbl, 0);
            MemMidLbl.Text = Fmt(_total / 2);
            Canvas.SetLeft(MemMidLbl, 0); Canvas.SetTop(MemMidLbl, h / 2 - 7);
            MemZeroLbl.Text = "0";
            Canvas.SetLeft(MemZeroLbl, 0); Canvas.SetTop(MemZeroLbl, h - 13);

            double elapsed = (n - 1) * intervalSec;
            MemTimeLeftLbl.Text = string.Format(CI, "{0}:{1:00}", (int)(elapsed / 60), (int)elapsed % 60);
            Canvas.SetLeft(MemTimeLeftLbl, Math.Max(2, w - (n - 1) * dx)); Canvas.SetTop(MemTimeLeftLbl, h - 13);
            MemTimeRightLbl.Text = "now";
            Canvas.SetLeft(MemTimeRightLbl, w - 30); Canvas.SetTop(MemTimeRightLbl, h - 13);
        }

        private void RenderUtil()
        {
            double w = _utilW, h = _utilH;
            int n = _util.Count;
            if (w < 20 || h < 12 || n == 0)
            {
                UtilGridPath.Data = null; UtilLinePath.Data = null;
                UtilMarker.Data = null; UtilCapLbl.Text = "";
                return;
            }
            double dx = w / Math.Max(1, App.MaxPoints - 1);
            var grid = new StringBuilder();
            grid.Append(ML(0, h / 2, w, h / 2));

            var coords = new StringBuilder();
            double lastX = 0, lastY = 0;
            for (int i = 0; i < n; i++)
            {
                double x = w - (n - 1 - i) * dx;
                double v = Math.Max(0, Math.Min(100, _util[i]));
                double y = h - v * (h - 2) / 100 - 1;
                coords.Append(string.Format(CI, " {0:0.#},{1:0.#}", x, y));
                lastX = x; lastY = y;
            }

            UtilGridPath.Data = G(grid.ToString());
            UtilLinePath.Data = G("M" + coords.ToString());
            UtilMarker.Data = G("M" + xy(lastX - 2, lastY - 2) + " l4,0 l0,4 l-4,0 Z");
            UtilCapLbl.Text = "GPU util " + (_utilCur < 0 ? "n/a" : string.Format(CI, "{0:0}%", _utilCur));
            Canvas.SetLeft(UtilCapLbl, 0); Canvas.SetTop(UtilCapLbl, 0);
        }

        private void RenderProcs(IReadOnlyList<NvSmi.Proc> procs)
        {
            if (procs.Count == 0)
            {
                ProcLine.Text = "procs: none";
                return;
            }
            List<NvSmi.Proc> sorted = new List<NvSmi.Proc>(procs);
            sorted.Sort(delegate(NvSmi.Proc a, NvSmi.Proc b) { return b.UsedMiB.CompareTo(a.UsedMiB); });
            var sb = new StringBuilder("procs:");
            int take = Math.Min(3, sorted.Count);
            for (int i = 0; i < take; i++)
            {
                if (i > 0) sb.Append("   ");
                sb.Append(string.Format(CI, "{0} {1:N0} MiB (pid {2})", sorted[i].Name, sorted[i].UsedMiB, sorted[i].Pid));
            }
            if (sorted.Count > take) sb.Append(string.Format(CI, "   +{0} more", sorted.Count - take));
            ProcLine.Text = sb.ToString();
        }

        // WPF Path.Data wants a Geometry object; Parse speaks the SVG path
        // syntax we build (M/L/m/l/H/V/C/Q/S/T/Z since .NET 4.5).
        private static Geometry G(string pathData) { return Geometry.Parse(pathData); }

        private static double Clamp01(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

        private string Stat(string label, double v, string unit)
        {
            if (double.IsNaN(v)) return label + " n/a";
            return string.Format(CI, "{0} {1:0}{2}", label, v, unit);
        }

        private string Fmt(double mib)
        {
            if (mib >= 1024) return string.Format(CI, "{0:0.#} GB", mib / 1024.0);
            return string.Format(CI, "{0:0} MiB", mib);
        }

        private string xy(double x, double y)
        {
            return string.Format(CI, "{0:0.#},{1:0.#}", x, y);
        }

        private string ML(double x1, double y1, double x2, double y2)
        {
            return string.Format(CI, "M{0:0.#},{1:0.#} L{2:0.#},{3:0.#} ", x1, y1, x2, y2);
        }
    }
}
