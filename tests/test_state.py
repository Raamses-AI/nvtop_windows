import unittest

from llmwatch import state


class SeriesTests(unittest.TestCase):
    def test_trim_at_maxlen(self):
        s = state.Series(4)
        for v in (1, 2, 3, 4, 5):
            s.push(v)
        self.assertEqual(s.values, [2, 3, 4, 5])

    def test_none_values_are_skipped_not_zeroed(self):
        s = state.Series(4)
        s.push(None)
        s.push(50)
        s.push(None)
        self.assertEqual(s.values, [50])
        self.assertEqual(s.last(), 50)

    def test_last_is_none_when_empty(self):
        self.assertIsNone(state.Series(4).last())

    def test_downsample_keeps_the_spikes(self):
        s = state.Series(100)
        for v in [10, 10, 90, 10, 10, 10, 10, 10, 10, 10]:
            s.push(v)
        buckets = s.downsample(5)
        self.assertEqual(len(buckets), 5)
        self.assertIn(90, buckets, "a 2-second spike must survive a narrow terminal")

    def test_downsample_short_history_is_returned_as_is(self):
        s = state.Series(100)
        s.push(1)
        s.push(2)
        self.assertEqual(s.downsample(50), [1, 2])

    def test_sparkline_width_matches_request(self):
        s = state.Series(100)
        for v in range(100):
            s.push(v)
        line = s.sparkline(37, 0, 100)
        self.assertEqual(len(line), 37)

    def test_sparkline_empty_history(self):
        self.assertEqual(state.Series(8).sparkline(20), "")

    def test_sparkline_clips_out_of_range(self):
        s = state.Series(8)
        s.push(-50)
        s.push(500)
        line = s.sparkline(2, 0, 100)
        self.assertEqual(line, state.SPARK[0] + state.SPARK[-1])


class ActivityTests(unittest.TestCase):
    def test_starts_idle(self):
        a = state.Activity()
        self.assertEqual(a.update(0.0, 0.0, 1.0), "idle")

    def test_utilisation_flips_it_active(self):
        a = state.Activity()
        self.assertEqual(a.update(10.0, 42.0, 1.0), "active")
        self.assertEqual(a.elapsed(15.0), 5.0)

    def test_power_alone_can_keep_it_active(self):
        a = state.Activity()
        self.assertEqual(a.update(10.0, 0.0, 40.0), "active")

    def test_drops_back_to_idle(self):
        a = state.Activity()
        a.update(10.0, 42.0, 40.0)
        self.assertEqual(a.update(20.0, 0.0, 0.0), "idle")
        self.assertEqual(a.elapsed(23.0), 3.0)

    def test_state_is_sticky_until_crossing(self):
        a = state.Activity()
        a.update(10.0, 50.0, 0.0)
        self.assertEqual(a.update(11.0, 40.0, 0.0), "active")
        self.assertEqual(a.elapsed(14.0), 4.0)

    def test_missing_readings_count_as_idle(self):
        a = state.Activity()
        self.assertEqual(a.update(1.0, None, None), "idle")


class AlertRuleTests(unittest.TestCase):
    def test_derived_hysteresis_floor(self):
        rule = state.AlertRule("temp", "temp", 85.0, "C")
        self.assertAlmostEqual(rule.resolved_off(), 85.0 - 4.25)

    def test_explicit_floor_is_respected(self):
        rule = state.AlertRule("temp", "temp", 85.0, "C", 60.0)
        self.assertEqual(rule.resolved_off(), 60.0)


class AlertEngineTests(unittest.TestCase):
    def setUp(self):
        self.alerts = state.AlertEngine(rules=[state.AlertRule("temp", "temp", 85.0, "C", 80.0)])

    def read(self, temp):
        reasons = self.alerts.evaluate({"GPU 0": {"temp": temp}})
        self.alerts.step(reasons)
        return reasons

    def test_below_threshold_is_silent(self):
        self.assertEqual(self.read(60), [])
        self.assertFalse(self.alerts.on)

    def test_crossing_up_arms(self):
        reasons = self.read(86)
        self.assertEqual(len(reasons), 1)
        self.assertIn("GPU 0", reasons[0])
        self.assertIn("85C", reasons[0])
        self.assertTrue(self.alerts.on)

    def test_hysteresis_holds_between_floor_and_trigger(self):
        self.read(86)
        self.assertEqual(len(self.read(82)), 1, "must not flicker off mid-cooldown")

    def test_drops_out_when_below_floor(self):
        self.read(86)
        self.assertEqual(self.read(79), [])
        self.assertFalse(self.alerts.on)

    def test_does_not_refire_without_crossing_the_trigger_again(self):
        self.read(86)
        self.read(79)
        self.assertEqual(self.read(84), [], "84 is under the trigger and was never armed")

    def test_each_gpu_arms_independently(self):
        alerts = state.AlertEngine(rules=[state.AlertRule("temp", "temp", 85.0, "C", 80.0)])
        reasons = alerts.evaluate({"GPU 0": {"temp": 70}, "GPU 1": {"temp": 91}})
        self.assertEqual(len(reasons), 1)
        self.assertIn("GPU 1", reasons[0])

    def test_missing_reading_never_alerts(self):
        self.assertEqual(self.read(None), [])

    def test_flash_alternates_while_alerting(self):
        self.read(90)
        phases = [self.alerts.flashing()]
        for _ in range(3):
            self.read(90)
            phases.append(self.alerts.flashing())
        self.assertEqual(phases, [False, True, False, True])

    def test_no_flashing_when_quiet(self):
        self.read(30)
        self.assertFalse(self.alerts.flashing())

    def test_peak_is_tracked_for_the_banner(self):
        self.read(87)
        self.read(93)
        self.read(81)
        self.assertAlmostEqual(max(self.alerts.peak_seen.values()), 93)


class UtilAndPowerAlertTests(unittest.TestCase):
    def test_util_rule(self):
        alerts = state.AlertEngine(rules=[state.AlertRule("util", "util", 100.0, "%", 95.0)])
        reasons = alerts.evaluate({"GPU 0": {"util": 100.0}})
        self.assertEqual(len(reasons), 1)

    def test_power_rule(self):
        alerts = state.AlertEngine(rules=[state.AlertRule("power", "power", 200.0, "W", 190.0)])
        reasons = alerts.evaluate({"GPU 2": {"power": 210.0}})
        self.assertEqual(len(reasons), 1)

    def test_no_rules_means_no_alerts(self):
        alerts = state.AlertEngine()
        self.assertEqual(alerts.evaluate({"GPU 0": {"temp": 200}}), [])


if __name__ == "__main__":
    unittest.main()
