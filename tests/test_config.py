import json
import os
import tempfile
import unittest

from llmwatch import config


class MergeTests(unittest.TestCase):
    def test_defaults_alone(self):
        merged = config.merge({}, "")
        self.assertEqual(merged["interval"], 0.5)
        self.assertEqual(merged["alert_on_temp"], 85.0)
        self.assertEqual(merged["alert_off_temp"], 80.0)

    def test_cli_beats_everything(self):
        os.environ["LLMWATCH_INTERVAL"] = "3"
        try:
            merged = config.merge({"interval": 2.0}, "")
        finally:
            os.environ.pop("LLMWATCH_INTERVAL", None)
        self.assertEqual(merged["interval"], 2.0)

    def test_none_in_cli_overrides_does_not_erase_a_value(self):
        merged = config.merge({"interval": None}, "")
        self.assertEqual(merged["interval"], 0.5)

    def test_unknown_keys_are_dropped(self):
        merged = config.merge({}, "")
        self.assertNotIn("not_a_setting", merged)

    def test_interval_has_a_floor(self):
        self.assertEqual(config.merge({"interval": 0.0}, "")["interval"], 0.05)

    def test_history_has_a_floor(self):
        self.assertGreaterEqual(config.merge({"history": 1}, "")["history"], 4)

    def test_alert_floor_is_clamped_below_the_trigger(self):
        merged = config.merge({"alert_on_temp": 85.0, "alert_off_temp": 90.0}, "")
        self.assertEqual(merged["alert_off_temp"], 84.0)

    def test_temp_zero_leaves_no_window(self):
        merged = config.merge({"alert_on_temp": 0.0}, "")
        self.assertLess(merged["alert_off_temp"], merged["alert_on_temp"])


class CoerceTests(unittest.TestCase):
    def test_bool_words(self):
        for raw in ("1", "true", "yes", "on"):
            self.assertTrue(config.coerce("bool", raw), raw)
        for raw in ("0", "false", "no", "off", ""):
            self.assertFalse(config.coerce("bool", raw), raw)

    def test_float_accepts_the_word_none(self):
        self.assertIsNone(config.coerce("float", "none"))
        self.assertIsNone(config.coerce("float", "off"))
        self.assertEqual(config.coerce("float", "85"), 85.0)

    def test_int_from_float_text(self):
        self.assertEqual(config.coerce("int", "12.0"), 12)


class EnvTests(unittest.TestCase):
    def setUp(self):
        self._saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved)

    def test_env_beats_the_config_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            config.write_config(path, {"interval": 1.0})
            os.environ["LLMWATCH_INTERVAL"] = "3"
            merged = config.merge({}, path)
        self.assertEqual(merged["interval"], 3.0)

    def test_alert_keys(self):
        os.environ["LLMWATCH_TEMP_ALERT"] = "70"
        os.environ["LLMWATCH_TEMP_FLOOR"] = "50"
        merged = config.merge({}, "")
        self.assertEqual(merged["alert_on_temp"], 70.0)
        self.assertEqual(merged["alert_off_temp"], 50.0)

    def test_no_color_standard_env(self):
        os.environ["NO_COLOR"] = "1"
        self.assertTrue(config.merge({}, "")["no_color"])

    def test_off_words_disable_a_float_alert(self):
        os.environ["LLMWATCH_UTIL_ALERT"] = "off"
        self.assertIsNone(config.merge({}, "")["alert_on_util"])


class FileTests(unittest.TestCase):
    def test_write_then_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            config.write_config(path, dict(config.DEFAULTS))
            data = json.load(open(path))
            self.assertEqual(data["alert_on_temp"], 85.0)
            self.assertEqual(config.from_file(path)["interval"], config.DEFAULTS["interval"])

    def test_missing_file_is_not_an_error(self):
        self.assertEqual(config.from_file("/definitely/not/here.json"), {})

    def test_broken_file_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "broken.json")
            with open(path, "w") as fh:
                fh.write("{not json")
            self.assertEqual(config.from_file(path), {})

    def test_unknown_keys_in_a_file_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w") as fh:
                fh.write('{"interval": 2.0, "not_a_setting": 7}')
            found = config.from_file(path)
        self.assertEqual(found, {"interval": 2.0})

    def test_LLMWATCH_CONFIG_env_selects_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            config.write_config(path, {"process_max": 3})
            os.environ["LLMWATCH_CONFIG"] = path
            try:
                merged = config.merge({}, "")
            finally:
                os.environ.pop("LLMWATCH_CONFIG", None)
        self.assertEqual(merged["process_max"], 3)


if __name__ == "__main__":
    unittest.main()
