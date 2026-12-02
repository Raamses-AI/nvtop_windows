using System;
using System.Windows;

namespace VramMonitor
{
    public partial class App : Application
    {
        // Tunables (CLI: --interval=1000  --history=120  --exe="C:\path\nvidia-smi.exe")
        public static int IntervalMs = 1000;   // poll cadence
        public static int MaxPoints = 120;     // rolling history (seconds at 1 s cadence)
        public static string ExeOverride = null;

        protected override void OnStartup(StartupEventArgs e)
        {
            ParseCli(Environment.GetCommandLineArgs());
            base.OnStartup(e);
        }

        private static void ParseCli(string[] args)
        {
            foreach (var a in args)
            {
                try
                {
                    if (a.StartsWith("--interval=")) IntervalMs = Clamp(int.Parse(a.Substring(11)), 200, 60000);
                    else if (a.StartsWith("--history=")) MaxPoints = Clamp(int.Parse(a.Substring(10)), 10, 10000);
                    else if (a.StartsWith("--exe=")) ExeOverride = a.Substring(6);
                }
                catch (Exception) { /* bad flag value: keep default */ }
            }
        }

        private static int Clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
    }
}
