"""AMD/rocm-smi backend: parsing and the RocmSource end to end.

The fixture output mirrors the formats documented at rocm.docs.amd.com, so
these tests pin the parser to the real shapes without needing an AMD GPU.
"""

import os
import sys
import tempfile
import unittest

from tests import fixtures
from llmwatch import amd
from llmwatch.sources import Device, Process, Snapshot


DEV = fixtures.AMD_DEV_OUTPUT


class UseParsingTests(unittest.TestCase):
    def test_util_percent_per_gpu(self):
        self.assertEqual(amd.parse_use(DEV), {0: 87.0, 1: 12.0})

    def test_missing_use_is_none_not_zero(self):
        self.assertEqual(amd.parse_use("GPU[0] : GPU use (%): N/A"), {0: None})


class MemInfoParsingTests(unittest.TestCase):
    def test_bytes_become_mib(self):
        mem = amd.parse_meminfo(DEV)
        total, used = mem[0]["total"], mem[0]["used"]
        self.assertIsNotNone(total)
        self.assertIsNotNone(used)
        self.assertAlmostEqual(total, 25769803776 / 1048576.0, places=6)
        self.assertAlmostEqual(used, 22548578304 / 1048576.0, places=6)
        self.assertAlmostEqual(mem[1]["used"], 1073741824 / 1048576.0, places=6)

    def test_no_gfx_blocks_leak_in(self):
        text = ("GPU[0] : VRAM Total Memory (B): 100\n"
                "GPU[0] : VRAM Total Used Memory (B): 50\n"
                "GPU[0] : GTT Total Memory (B): 999\n")
        mem = amd.parse_meminfo(text)
        self.assertEqual(sorted(mem[0]), ["total", "used"])


class TempParsingTests(unittest.TestCase):
    def test_edge_sensor_is_preferred(self):
        temps = amd.parse_temp(DEV)
        self.assertEqual(temps[0], 74.0)  # edge, not junction 81 or memory 68
        self.assertEqual(temps[1], 45.0)

    def test_unlabelled_sensor_falls_back(self):
        text = "GPU[2] : Temperature (Sensor #1) (C): 55.0\n"
        self.assertEqual(amd.parse_temp(text), {2: 55.0})

    def test_memory_sensor_is_not_the_fallback(self):
        text = ("GPU[0] : Temperature (Sensor memory) (C): 68.0\n"
                "GPU[0] : Temperature (Sensor edge) (C): 70.0\n")
        self.assertEqual(amd.parse_temp(text)[0], 70.0)


class PowerParsingTests(unittest.TestCase):
    def test_package_power_per_gpu(self):
        self.assertEqual(amd.parse_power(DEV), {0: 285.0, 1: 11.0})

    def test_socket_power_spelling_too(self):
        text = "GPU[0] : Current Socket Graphics Package Power (W): 300.0\n"
        self.assertEqual(amd.parse_power(text), {0: 300.0})


class ProductParsingTests(unittest.TestCase):
    def test_card_series_is_the_name(self):
        names = amd.parse_product(DEV)
        self.assertEqual(names[0], fixtures.AMD_CARD_SERIES)
        self.assertEqual(names[1], "AMD Radeon RX 7600")

    def test_series_wins_over_model(self):
        text = ("GPU[0] : Card model: 0x74a1\n"
                "GPU[0] : Card Series: AMD Instinct MI300X OAM\n")
        self.assertEqual(amd.parse_product(text)[0], "AMD Instinct MI300X OAM")


class VersionParsingTests(unittest.TestCase):
    def test_lib_version_is_preferred(self):
        self.assertEqual(amd.parse_version(fixtures.AMD_VERSION_OUTPUT), "6.2.4")

    def test_old_rocm_smi_without_version(self):
        self.assertEqual(amd.parse_version("some usage banner"), "")


class PidParsingTests(unittest.TestCase):
    def test_rows_split_per_gpu_and_convert_to_mib(self):
        procs = amd.parse_pids(fixtures.AMD_PROC_OUTPUT)
        by_pid = {p.pid: p for p in procs}
        self.assertEqual(len(procs), 2)
        self.assertAlmostEqual(by_pid[999999911].used_mib, 22548578304 / 1048576.0)
        self.assertEqual(by_pid[999999911].uuid, "gpu:0")
        self.assertEqual(by_pid[999999911].name, "llama-server")

    def test_multi_gpu_row_becomes_one_row_per_gpu(self):
        text = ("KFD process information:\n"
                "PID PROCESS NAME GPU(s) VRAM USED SDMA USED CU OCCUPANCY\n"
                "7 llama-server 0,1 1048576 0 0\n")
        procs = amd.parse_pids(text)
        self.assertEqual(sorted(p.uuid for p in procs), ["gpu:0", "gpu:1"])

    def test_header_and_banner_lines_are_ignored(self):
        text = ("======================= ROCm System Management Interface ===\n"
                "KFD process information:\n"
                "PID PROCESS NAME GPU(s) VRAM USED SDMA USED CU OCCUPANCY\n")
        self.assertEqual(amd.parse_pids(text), [])


class PidGpusParsingTests(unittest.TestCase):
    def test_rows_map_pid_to_gpu_indices(self):
        self.assertEqual(amd.parse_pidgpus(fixtures.AMD_PIDGPUS_OUTPUT),
                         {999999911: [0], 999999912: [1]})

    def test_missing_section_is_empty(self):
        self.assertEqual(amd.parse_pidgpus(""), {})


class BuildTests(unittest.TestCase):
    def test_devices_carry_every_metric(self):
        devices = amd.build_devices(DEV, "")
        self.assertEqual([d.index for d in devices], ["GPU 0", "GPU 1"])
        d = devices[0]
        self.assertEqual(d.name, fixtures.AMD_CARD_SERIES)
        self.assertAlmostEqual(d.used_mib, 22548578304 / 1048576.0)
        self.assertEqual(d.util_pct, 87.0)
        self.assertEqual(d.temp_c, 74.0)
        self.assertEqual(d.power_w, 285.0)
        self.assertAlmostEqual(d.frac, (22548578304 / 25769803776))

    def test_gpu_without_product_name_still_shows(self):
        text = "GPU[0] : GPU use (%): 5\n"
        devices = amd.build_devices(text, "")
        self.assertEqual(devices[0].index, "GPU 0")
        self.assertEqual(devices[0].name, "AMD GPU 0")

    def test_processes_bind_to_devices_by_label(self):
        devices = amd.build_devices(DEV, "")
        procs = amd.build_processes(DEV, fixtures.AMD_PROC_OUTPUT)
        labels = {d.uuid for d in devices}
        for p in procs:
            self.assertIn(p.uuid, labels)


class RocmSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "rocm-smi")
        fixtures.write_fake_rocm_smi(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_snapshot_has_devices_processes_and_version(self):
        snap = amd.RocmSource(exe=self.path).snapshot()
        self.assertEqual(snap.error, "")
        self.assertEqual(snap.backend, "amd")
        self.assertEqual(len(snap.devices), 2)
        self.assertEqual(len(snap.processes), 2)
        self.assertEqual(snap.smi_version, "6.2.4")

    def test_missing_binary_reports_error_not_traceback(self):
        snap = amd.RocmSource(exe="/definitely/not/here").snapshot()
        self.assertEqual(snap.devices, [])
        self.assertIn("rocm-smi not found", snap.error)

    def test_timeout_reports_error(self):
        if sys.platform == "win32":
            self.skipTest("timeout stand-in is a POSIX script")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hang")
            with open(path, "w") as fh:
                fh.write("#!/bin/sh\nsleep 30\n")
            os.chmod(path, 0o755)
            snap = amd.RocmSource(exe=path, timeout=0.5).snapshot()
        self.assertIn("timed out", snap.error)

    def test_pids_failure_does_not_sink_the_gpu_list(self):
        path = os.path.join(self.tmp.name, "rocm-nopids")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("#!" + sys.executable + "\n"
                     "import sys\n"
                     "if '--showpids' in sys.argv:\n"
                     "    sys.stderr.write('no support\\n')\n"
                     "    sys.exit(1)\n"
                     "sys.stdout.write(" + repr(fixtures.AMD_DEV_OUTPUT) + ")\n")
        os.chmod(path, 0o755)
        snap = amd.RocmSource(exe=path).snapshot()
        self.assertEqual(snap.error, "")
        self.assertEqual(len(snap.devices), 2)
        self.assertEqual(snap.processes, [])

    def test_env_var_is_honoured(self):
        os.environ["LLMWATCH_SMI_AMD"] = self.path
        try:
            self.assertEqual(amd.probe(None), self.path)
        finally:
            del os.environ["LLMWATCH_SMI_AMD"]


class ProbeTests(unittest.TestCase):
    def test_explicit_missing_path_returns_none(self):
        self.assertIsNone(amd.probe("/definitely/not/here"))

    def test_sources_probe_routes_to_amd(self):
        from llmwatch import sources

        os.environ["LLMWATCH_SMI_AMD"] = "/definitely/not/here"
        try:
            self.assertIsNone(sources.probe(backend="amd"))
        finally:
            del os.environ["LLMWATCH_SMI_AMD"]


if __name__ == "__main__":
    unittest.main()