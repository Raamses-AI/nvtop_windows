import unittest

from llmwatch import render as R
from llmwatch import sources
from llmwatch.engine import group_by_pid
from llmwatch.state import Series
from tests import fixtures


def sample_view(alert_on=False, flash=False, reasons=None):
    procs = sources.parse_processes(fixtures.PROC_CSV)
    devices = [
        {"index": "GPU 0", "uuid": fixtures.GPU_UUID_3060, "name": "GeForce RTX 3060",
         "used_mib": 11227.0, "total_mib": 12288.0, "free_mib": 1061.0,
         "util_pct": 71.0, "temp_c": 46.0, "power_w": 14.4, "power_limit_w": 175.0,
         "frac": 0.9, "hot": False},
        {"index": "GPU 1", "uuid": fixtures.GPU_UUID_2070, "name": "GeForce RTX 2070",
         "used_mib": 7003.0, "total_mib": 8192.0, "free_mib": 1189.0,
         "util_pct": 0.0, "temp_c": 43.0, "power_w": 4.44, "power_limit_w": 175.0,
         "frac": 0.85, "hot": False},
        {"index": "GPU 2", "uuid": fixtures.GPU_UUID_5070, "name": "GeForce RTX 5070",
         "used_mib": 11082.0, "total_mib": 12288.0, "free_mib": 1206.0,
         "util_pct": 0.0, "temp_c": 46.0, "power_w": None, "power_limit_w": None,
         "frac": 0.9, "hot": False},
    ]
    series = {}
    for d in devices:
        hist = {}
        for key in ("util", "temp", "power", "frac"):
            s = Series(60)
            for v in range(60):
                s.push(float(v % 100))
            hist[key] = s
        series[d["index"]] = hist
    engines = group_by_pid(procs, {fixtures.PID_ENGINE: fixtures.STRATA_CMDLINE},
                           {d["uuid"]: d["index"] for d in devices})
    return {
        "devices": devices,
        "series": series,
        "engines": engines,
        "processes": [{"pid": p.pid, "name": p.name, "used_mib": p.used_mib,
                       "device_index": d, "cmdline": ""}
                      for p, d in zip(procs, ["GPU 0", "GPU 1", "GPU 2", "GPU 0"])],
        "activity": {"state": "active", "elapsed": 128.0},
        "alert_on": alert_on,
        "flash": flash,
        "reasons": reasons or [],
        "error": "",
        "ts": 1000.0,
        "smi_version": "4.6.0",
    }


BASE_CFG = {"fahrenheit": False, "no_plot": False, "show_engines": True,
            "show_processes": True, "process_max": 10, "_flash": False}

COLOR = R.Palette(True)
PLAIN = R.Palette(False)


class TextHelperTests(unittest.TestCase):
    def test_visible_len_ignores_escapes(self):
        self.assertEqual(R.visible_len("\x1b[31mred\x1b[0m"), 3)

    def test_clip_keeps_visible_width(self):
        clipped = R.clip("\x1b[31m" + "x" * 50 + "\x1b[0m", 20)
        self.assertEqual(R.visible_len(clipped), 20)
        self.assertIn("\x1b[31m", clipped)

    def test_clip_short_text_untouched(self):
        self.assertEqual(R.clip("abc", 10), "abc")

    def test_human_mib(self):
        self.assertEqual(R.human_mib(11227), "11.0G")
        self.assertEqual(R.human_mib(512), "512M")
        self.assertEqual(R.human_mib(None), "?")

    def test_human_elapsed(self):
        self.assertEqual(R.human_elapsed(9), "9s")
        self.assertEqual(R.human_elapsed(128), "2m8s")
        self.assertEqual(R.human_elapsed(3725), "1h2m")

    def test_fahrenheit_conversion(self):
        self.assertEqual(R.temp_str(46, True), "115F")
        self.assertEqual(R.temp_str(46, False), "46C")
        self.assertEqual(R.temp_str(None, True), "?C")

    def test_bar_width(self):
        self.assertEqual(len(R.bar(0.5, 12)), 12)
        self.assertEqual(R.bar(None, 8), "-" * 8)


class ResizeTests(unittest.TestCase):
    """The whole point: whatever the window does, the frame fits and is clean."""

    def test_every_line_fits_the_width(self):
        for cols in (R.MIN_COLS, 45, 60, R.COMPACT_COLS - 1, 80, 100, 200):
            view = sample_view()
            lines = R.frame_lines(view, cols, 40, COLOR, dict(BASE_CFG))
            for line in lines:
                self.assertLessEqual(R.visible_len(line), cols,
                                     "width %d overflow: %r" % (cols, line))

    def test_narrow_terminal_drops_plots_not_data(self):
        narrow = R.frame_lines(sample_view(), 50, 40, PLAIN, dict(BASE_CFG))
        wide = R.frame_lines(sample_view(), 120, 40, PLAIN, dict(BASE_CFG))
        narrow_text = "\n".join(narrow)
        wide_text = "\n".join(wide)
        self.assertNotIn("util  ", narrow_text)
        self.assertIn("util  ", wide_text)
        for text in (narrow_text, wide_text):
            for token in ("GPU 0", "GPU 1", "GPU 2", "11227", "coder-iq1_m"):
                self.assertIn(token if token != "11227" else "11.0G", text)

    def test_all_three_gpus_survive_a_shrink(self):
        view = sample_view()
        lines = "\n".join(R.frame_lines(view, 30, 40, PLAIN, dict(BASE_CFG)))
        self.assertIn("GPU 0", lines)
        self.assertIn("GPU 1", lines)
        self.assertIn("GPU 2", lines)

    def test_rows_are_capped(self):
        view = sample_view()
        lines = R.frame_lines(view, 100, 8, PLAIN, dict(BASE_CFG))
        self.assertLessEqual(len(lines), 8)

    def test_compose_clears_leftover_rows(self):
        frame = R.compose(R.frame_lines(sample_view(), 100, 30, PLAIN, dict(BASE_CFG)))
        self.assertTrue(frame.startswith("\x1b[H"))
        self.assertTrue(frame.endswith("\x1b[J"))
        self.assertEqual(frame.count("\x1b[K"), len(R.frame_lines(sample_view(), 100, 30, PLAIN, dict(BASE_CFG))))


class ColorTests(unittest.TestCase):
    def test_alert_is_red_and_flashes(self):
        cfg = dict(BASE_CFG)
        cfg["_flash"] = True
        bright = "\n".join(R.frame_lines(sample_view(True, True, ["GPU 1 temp 92C >= 85C"]), 100, 40, COLOR, cfg))
        dim = "\n".join(R.frame_lines(sample_view(True, False, ["GPU 1 temp 92C >= 85C"]), 100, 40, COLOR,
                                               dict(BASE_CFG)))
        self.assertIn("91", bright)
        self.assertNotIn("91", dim)
        self.assertIn("ALERT", bright)
        self.assertIn("GPU 1 temp 92C", bright)

    def test_no_color_means_no_escapes(self):
        text = "\n".join(R.frame_lines(sample_view(True, True, ["GPU 1 temp 92C >= 85C"]), 100, 40, PLAIN,
                                            dict(BASE_CFG)))
        self.assertNotIn("\x1b", text)
        self.assertIn("ALERT", text)

    def test_no_plot_hides_sparklines(self):
        cfg = dict(BASE_CFG)
        cfg["no_plot"] = True
        text = "\n".join(R.frame_lines(sample_view(), 120, 40, PLAIN, cfg))
        self.assertNotIn("temp  ", text)

    def test_sparklines_are_three_times_the_old_plot_width(self):
        dev = sample_view()["devices"][0]
        hist = {}
        for key in ("util", "temp"):
            s = Series(240)
            for v in range(200):
                s.push(float(v % 100))
            hist[key] = s
        util = [x for x in R.render_device(dev, hist, R.Palette(False), 90, {}, True)
                if x.startswith("util  ")][0]
        temp = [x for x in R.render_device(dev, hist, R.Palette(False), 90, {}, True)
                if x.startswith("temp  ")][0]
        self.assertGreater(len(util) - len("util  "), 60)
        self.assertLessEqual(len(util), 90)
        self.assertGreater(len(temp) - len("temp  "), 60)
        self.assertLessEqual(len(temp), 90)
        # A very wide terminal still stops at SPARK_MAX, so the row cannot run
        # past the screen on resize.
        wide = [x for x in R.render_device(dev, hist, R.Palette(False), 400, {}, True)
                if x.startswith("util  ")][0]
        self.assertEqual(len(wide) - len("util  "), R.SPARK_MAX)

    def test_color_disabled_for_pipes(self):
        class NotATty:
            def isatty(self):
                return False

        self.assertFalse(R.color_enabled(False, NotATty()))

    def test_no_color_env_wins(self):
        import os

        os.environ["NO_COLOR"] = "1"
        try:
            class Tty:
                def isatty(self):
                    return True

            self.assertFalse(R.color_enabled(False, Tty()))
        finally:
            del os.environ["NO_COLOR"]


class UtilColourTests(unittest.TestCase):
    def test_nvtop_thresholds(self):
        self.assertEqual(R.util_colour(43.0), R.GREEN)
        self.assertEqual(R.util_colour(75.0), R.YELLOW)
        self.assertEqual(R.util_colour(90.0), R.RED)
        self.assertEqual(R.util_colour(None), R.GREY)

    def test_the_bar_follows_vram_and_the_number_follows_utilization(self):
        dev = sample_view()["devices"][0]  # 90 % VRAM, 71 % utilization
        rows = R.render_device(dev, {}, R.Palette(True), 90, {}, True)
        self.assertIn(R.RED, rows[1])              # bar: memory nearly full
        self.assertIn(R.GREEN + "71", rows[1])     # util: still comfortable

    def test_a_saturated_row_goes_red(self):
        dev = dict(sample_view()["devices"][0], util_pct=95.0)
        rows = R.render_device(dev, {}, R.Palette(True), 90, {}, True)
        self.assertIn(R.RED, rows[1])

    def test_plain_frames_carry_no_colour_at_all(self):
        dev = dict(sample_view()["devices"][0], util_pct=95.0)
        rows = R.render_device(dev, {}, R.Palette(False), 90, {}, True)
        self.assertNotIn("\x1b[", "\n".join(rows))


class TerminalSizeTests(unittest.TestCase):
    def test_fallback_is_usable(self):
        cols, rows = R.terminal_size()
        self.assertGreaterEqual(cols, R.MIN_COLS)
        self.assertGreaterEqual(rows, 6)

    def test_env_columns_is_honoured(self):
        import os

        os.environ["COLUMNS"] = "33"
        try:
            cols, _ = R.terminal_size()
            self.assertGreaterEqual(cols, 33)
        finally:
            del os.environ["COLUMNS"]


if __name__ == "__main__":
    unittest.main()
