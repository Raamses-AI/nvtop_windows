namespace VramMonitor
{
    // NvSmi.cs reads tunables from App (the WPF app's class). In the terminal
    // build there is no XAML App, so this stub supplies the same knobs.
    public static class App
    {
        public static int IntervalMs = 1000;
        public static int MaxPoints = 120;
        public static string ExeOverride = null;
    }
}
