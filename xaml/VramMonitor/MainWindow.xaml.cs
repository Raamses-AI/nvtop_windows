using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Input;

namespace VramMonitor
{
    public partial class MainWindow : Window
    {
        private readonly CultureInfo CI = CultureInfo.InvariantCulture;
        private readonly Dictionary<string, GPUPanelView> _panels = new Dictionary<string, GPUPanelView>();
        private readonly List<NvSmi.Proc> _noProcs = new List<NvSmi.Proc>();
        private string _exe = null;
        private CancellationTokenSource _cts = null;
        private bool _paused = false;
        private bool _running = false;
        private int _tick = 0;

        public MainWindow()
        {
            InitializeComponent();
            this.KeyDown += OnKey;
            Start();
        }

        private void Start()
        {
            if (_running) return;
            _running = true;
            _paused = false;
            _tick = 0;
            StatusLbl.Text = "probing nvidia-smi...";
            var t = new Thread(() =>
            {
                string exe = NvSmi.Probe();
                Dispatcher.Invoke(() =>
                {
                    if (exe == null)
                    {
                        _running = false;
                        StatusLbl.Foreground = Palette.Red;
                        StatusLbl.Text = "nvidia-smi not found - install the NVIDIA driver, or pass --exe=\"C:\\path\\nvidia-smi.exe\". Press R to retry.";
                        return;
                    }
                    _exe = exe;
                    BeginLoop();
                });
            });
            t.IsBackground = true;
            t.Start();
        }

        private void BeginLoop()
        {
            _cts = new CancellationTokenSource();
            var token = _cts.Token;
            var t = new Thread(() =>
            {
                try
                {
                    while (!token.IsCancellationRequested)
                    {
                        if (!_paused)
                        {
                            var q = NvSmi.Query(_exe);
                            if (q.Error.Length > 0)
                            {
                                Dispatcher.Invoke(() => Fail(q.Error));
                                return;
                            }
                            Dispatcher.Invoke(() => Apply(q));
                        }
                        Thread.Sleep(App.IntervalMs);
                    }
                }
                catch (Exception ex)
                {
                    Dispatcher.Invoke(() => Fail(ex.Message));
                }
            });
            t.IsBackground = true;
            t.Start();
        }

        private void Apply(NvSmi.Snapshot q)
        {
            Dictionary<string, List<NvSmi.Proc>> byU = new Dictionary<string, List<NvSmi.Proc>>();
            foreach (var p in q.Procs)
            {
                if (!byU.ContainsKey(p.Uuid)) byU[p.Uuid] = new List<NvSmi.Proc>();
                byU[p.Uuid].Add(p);
            }

            StringBuilder title = new StringBuilder("VRAM Monitor (nvtop-style)");
            foreach (var d in q.Devs)
            {
                GPUPanelView panel;
                if (!_panels.TryGetValue(d.Uuid, out panel))
                {
                    panel = new GPUPanelView();
                    _panels[d.Uuid] = panel;
                    GpusHost.Children.Add(panel);
                }
                List<NvSmi.Proc> list;
                if (!byU.TryGetValue(d.Uuid, out list)) list = _noProcs;
                panel.Update(d, list);

                if (!double.IsNaN(d.UsedMiB) && d.TotalMiB > 0)
                    title.Append(string.Format(CI, " | {0} {1:0}%", d.Index, d.UsedMiB / d.TotalMiB * 100));
            }

            _tick++;
            this.Title = title.ToString();
            StatusLbl.Foreground = Palette.Dim;
            StatusLbl.Text = string.Format(
                CI,
                "live  update #{0}  every {1} ms  history {2} pts   (Esc quit   Space pause   R retry)",
                _tick, App.IntervalMs, App.MaxPoints);
        }

        private void Fail(string msg)
        {
            _running = false;
            _paused = true;
            _cts = null;
            StatusLbl.Foreground = Palette.Red;
            StatusLbl.Text = "stopped: " + msg + "   (press R to retry)";
        }

        // nvtop-style keyboard: q/Esc quit, Space pause, r/R refresh.
        private void OnKey(object sender, KeyEventArgs e)
        {
            if (e.Key == Key.Escape)
            {
                this.Close();
            }
            else if (e.Key == Key.Space)
            {
                _paused = !_paused;
                StatusLbl.Text = _paused ? "PAUSED   (Space resumes)" : StatusLbl.Text;
                e.Handled = true;
            }
            else if (e.Key == Key.R)
            {
                Start();
                e.Handled = true;
            }
        }
    }
}
