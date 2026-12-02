using System.Windows.Media;

namespace VramMonitor
{
    // nvtop coloring: bars/graphs are green, turn yellow at 75%, red at 90%.
    public static class Palette
    {
        public static readonly SolidColorBrush Green  = Make(255, 62, 191, 124);
        public static readonly SolidColorBrush Yellow = Make(255, 226, 183, 56);
        public static readonly SolidColorBrush Red    = Make(255, 226, 87, 76);
        public static readonly SolidColorBrush Cyan   = Make(255, 86, 184, 224);
        public static readonly SolidColorBrush Dim    = Make(255, 95, 113, 131);

        public static SolidColorBrush For(double frac)
        {
            if (frac < 0.75) return Green;
            if (frac < 0.90) return Yellow;
            return Red;
        }

        public static SolidColorBrush FillFor(double frac)
        {
            if (frac < 0.75) return Make(80, 62, 191, 124);
            if (frac < 0.90) return Make(80, 226, 183, 56);
            return Make(80, 226, 87, 76);
        }

        private static SolidColorBrush Make(byte a, byte r, byte g, byte b)
        {
            var br = new SolidColorBrush(Color.FromArgb(a, r, g, b));
            br.Freeze();
            return br;
        }
    }
}
