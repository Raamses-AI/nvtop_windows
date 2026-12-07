import os
import sys
import tempfile
import unittest

from tests import fixtures
from llmwatch import sources


class NumTests(unittest.TestCase):
    def test_plain_numbers(self):
        self.assertEqual(sources.num("11227"), 11227.0)
        self.assertEqual(sources.num("14.40"), 14.4)

    def test_unsupported_tokens(self):
        for raw in ("[Not Supported]", "N/A", "n/a", "", "null", "none", "Err", "?"):
            self.assertIsNone(sources.num(raw), raw)

    def test_windows_crlf(self):
        rows = sources.parse_devices(fixtures.GPU_CSV)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].index, "GPU 0")

    def test_index_normalised_to_gpu_label(self):
        rows = sources.parse_devices("GPU-7, uuid, name, 1, 2, 3, 4, 5, 6, 7")
        self.assertEqual(rows[0].index, "GPU-7")


class DeviceParsingTests(unittest.TestCase):
    def setUp(self):
        self.rows = sources.parse_devices(fixtures.GPU_CSV)

    def test_three_devices_present(self):
        self.assertEqual([r.index for r in self.rows], ["GPU 0", "GPU 1", "GPU 2"])

    def test_memory(self):
        self.assertEqual(self.rows[0].used_mib, 11227.0)
        self.assertEqual(self.rows[0].total_mib, 12288.0)
        self.assertEqual(self.rows[1].used_mib, 7003.0)

    def test_not_supported_becomes_none_not_zero(self):
        self.assertIsNone(self.rows[2].power_w)
        self.assertIsNone(self.rows[2].power_limit_w)

    def test_fraction_is_clamped(self):
        self.assertAlmostEqual(self.rows[0].frac, 11227.0 / 12288.0)
        # GPU 2 has no power telemetry, but VRAM fraction still computes
        self.assertAlmostEqual(self.rows[2].frac, 11082.0 / 12288.0)

    def test_uuid_round_trip(self):
        self.assertEqual(self.rows[1].uuid, fixtures.GPU_UUID_2070)


class ProcessParsingTests(unittest.TestCase):
    def setUp(self):
        self.procs = sources.parse_processes(fixtures.PROC_CSV)

    def test_rows_and_pid(self):
        self.assertEqual(len(self.procs), 4)
        self.assertEqual(self.procs[0].pid, fixtures.PID_ENGINE)

    def test_sum_for_one_pid_across_gpus(self):
        same = [p for p in self.procs if p.pid == fixtures.PID_ENGINE]
        self.assertEqual(len(same), 3)
        self.assertEqual(sum(p.used_mib for p in same), 5612 + 3221 + 2190)

    def test_comma_in_process_name_is_kept(self):
        commas = [p for p in self.procs if p.pid == fixtures.PID_OTHER][0]
        self.assertIn("with a comma", commas.cmdline)
        self.assertEqual(commas.name, "python, with a comma")

    def test_driver_quotes_around_a_name_come_off(self):
        row = '7, GPU-11111111-1111-1111-1111-111111111111, 12, "/x/llama-server, with a comma"'
        p = sources.parse_processes(row)[0]
        self.assertEqual(p.pid, 7)
        self.assertIn("with a comma", p.cmdline)
        self.assertEqual(p.name, "llama-server, with a comma")

    def test_bad_pid_line_is_skipped(self):
        self.assertEqual(sources.parse_processes("not-a-pid, uuid, 1, x"), [])

    def test_missing_memory_is_none(self):
        p = sources.parse_processes("7, uuid, [Not Supported], prog")[0]
        self.assertIsNone(p.used_mib)


class ProbeTests(unittest.TestCase):
    def test_explicit_missing_path_returns_none(self):
        self.assertIsNone(sources.probe("/definitely/not/here"))

    def test_env_var_is_honoured(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "smi")
            open(path, "w").close()
            os.environ["LLMWATCH_SMI"] = path
            try:
                self.assertEqual(sources.probe(None), path)
            finally:
                del os.environ["LLMWATCH_SMI"]

    def test_system_path_is_preferred_over_nothing(self):
        found = sources.probe(None)
        if found:
            self.assertTrue(os.path.exists(found))


class SmiSourceErrorTests(unittest.TestCase):
    def test_missing_binary_reports_error_not_traceback(self):
        src = sources.SmiSource(exe="/definitely/not/here")
        snap = src.snapshot()
        self.assertEqual(snap.devices, [])
        self.assertIn("nvidia-smi not found", snap.error)

    def test_timeout_reports_error(self):
        if sys.platform == "win32":
            self.skipTest("timeout stand-in is a POSIX script")
        # The stand-in must hang for sure: python with nvidia-smi args exits
        # with code 2 almost instantly, which races the timeout and made this
        # test flaky. A script that sleeps always times out.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hang")
            with open(path, "w") as fh:
                fh.write("#!/bin/sh\nsleep 30\n")
            os.chmod(path, 0o755)
            src = sources.SmiSource(exe=path, timeout=0.5)
            snap = src.snapshot()
        self.assertIn("timed out", snap.error)


class FakeSmiSnapshotTests(unittest.TestCase):
    def test_snapshot_against_fake_smi(self):
        import tempfile

        if sys.platform == "win32":
            self.skipTest("fake nvidia-smi is a POSIX script")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nvidia-smi")
            fixtures.write_fake_smi(path)
            snap = sources.SmiSource(exe=path).snapshot()
            self.assertEqual(len(snap.devices), 3)
            self.assertEqual(len(snap.processes), 4)
            self.assertEqual(snap.error, "")
            self.assertIn("4.6.0", snap.smi_version)


if __name__ == "__main__":
    unittest.main()
