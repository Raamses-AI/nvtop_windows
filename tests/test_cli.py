import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

from llmwatch import cli
from tests import fixtures

POSIX_ONLY = sys.platform == "win32"


def make_fake_smi(tmpdir, gpu_csv=None, proc_csv=None):
    """A stand-in nvidia-smi: answers --version and the two CSV queries."""
    gpu = gpu_csv if gpu_csv is not None else fixtures.GPU_CSV
    proc = proc_csv if proc_csv is not None else fixtures.PROC_CSV
    path = os.path.join(tmpdir, "nvidia-smi")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "#!" + sys.executable + "\n"
            "import sys\n"
            "a = ' '.join(sys.argv[1:])\n"
            "GPU = " + repr(gpu) + "\n"
            "PROC = " + repr(proc) + "\n"
            "if '--version' in a:\n"
            "    print('NVIDIA-SMI 550.0.0  Driver Version: 550.0.0')\n"
            "elif '--query-gpu' in a:\n"
            "    sys.stdout.write(GPU)\n"
            "elif '--query-compute-apps' in a:\n"
            "    sys.stdout.write(PROC)\n"
        )
    os.chmod(path, 0o755)
    return path


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class FakeSmiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.smi = make_fake_smi(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_version_flag(self):
        rc, out, _ = run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertIn("llmwatch", out)

    def test_once_prints_a_frame_with_every_gpu(self):
        rc, out, _ = run_cli(["-s", self.smi, "--once", "--no-ansi", "--no-color"])
        self.assertEqual(rc, 0)
        for index in ("GPU 0", "GPU 1", "GPU 2"):
            self.assertIn(index, out)
        self.assertIn("strata", out)
        self.assertNotIn("GPU GPU", out)

    def test_json_mode_is_machine_readable(self):
        rc, out, _ = run_cli(["-s", self.smi, "--once", "--json"])
        self.assertEqual(rc, 0)
        record = json.loads(out.strip())
        self.assertEqual(len(record["devices"]), 3)
        self.assertEqual(record["engines"][0]["family"], "strata")
        self.assertEqual(sorted(record["engines"][0]["device_indices"]),
                         ["GPU 0", "GPU 1", "GPU 2"])

    def test_a_cold_gpu_does_not_alert(self):
        rc, out, _ = run_cli(["-s", self.smi, "--once", "--no-ansi", "--alert-temp", "85"])
        self.assertEqual(rc, 0)
        self.assertNotIn("ALERT", out)

    def test_a_hot_gpu_alerts_and_can_set_exit_code(self):
        hot = fixtures.GPU_CSV.replace(", 46, ", ", 92, ").replace(", 43, ", ", 90, ")
        smi = make_fake_smi(self.tmp.name, gpu_csv=hot)
        rc, out, _ = run_cli(["-s", smi, "--once", "--no-ansi",
                              "--alert-temp", "85", "--exit-on-alert"])
        self.assertEqual(rc, 2)
        self.assertIn("ALERT", out)
        self.assertIn("92C", out)

    def test_fahrenheit_thresholds_are_fahrenheit(self):
        # 92 C is 197.6 F, so a 190 F threshold can only arm if the unit follows
        # --fahrenheit through readings, rules and the printed reason.
        hot = fixtures.GPU_CSV.replace(", 46, ", ", 92, ").replace(", 43, ", ", 90, ")
        smi = make_fake_smi(self.tmp.name, gpu_csv=hot)
        rc, out, _ = run_cli(["-s", smi, "--once", "--no-ansi", "--fahrenheit",
                              "--alert-temp", "190", "--alert-temp-floor", "180"])
        self.assertIn("ALERT", out)
        self.assertIn("198F", out)
        self.assertIn(">= 190F", out)

    def test_the_same_threshold_stays_celsius_without_fahrenheit(self):
        rc, out, _ = run_cli(["-s", self.smi, "--once", "--no-ansi", "--alert-temp", "190"])
        self.assertEqual(rc, 0)
        self.assertNotIn("ALERT", out)

    def test_frames_stops_at_n(self):
        rc, out, _ = run_cli(["-s", self.smi, "--frames", "2", "--interval", "0.05",
                              "--no-ansi", "--no-color"])
        self.assertEqual(rc, 0)
        heads = [ln for ln in out.splitlines() if ln.startswith("GPU 0")]
        self.assertEqual(len(heads), 2)

    def test_resize_between_frames_does_not_break_the_run(self):
        os.environ["COLUMNS"] = "120"
        try:
            rc, wide, _ = run_cli(["-s", self.smi, "--frames", "1", "--interval", "0.05",
                                   "--no-color"])
        finally:
            os.environ.pop("COLUMNS", None)
        os.environ["COLUMNS"] = "40"
        try:
            rc, narrow, _ = run_cli(["-s", self.smi, "--frames", "1", "--interval", "0.05",
                                     "--no-color"])
        finally:
            os.environ.pop("COLUMNS", None)
        self.assertEqual(rc, 0)
        for line in narrow.splitlines():
            self.assertLessEqual(len(line), 60)
        self.assertIn("GPU 2", narrow)
        self.assertIn("GPU 2", wide)

    def test_write_config_emits_a_readable_file(self):
        path = os.path.join(self.tmp.name, "cfg.json")
        rc, _, _ = run_cli(["--write-config", path])
        self.assertEqual(rc, 0)
        with open(path) as fh:
            data = json.load(fh)
        self.assertIn("alert_on_temp", data)
        rc, out, _ = run_cli(["-c", path, "-s", self.smi, "--once", "--no-ansi"])
        self.assertEqual(rc, 0)

    def test_a_missing_binary_is_reported_not_traced(self):
        rc, out, err = run_cli(["-s", "/no/such/nvidia-smi", "--once"])
        self.assertEqual(rc, 3)
        self.assertNotIn("Traceback", err)
        self.assertIn("nvidia-smi", out + err)


class AmdBackendTests(unittest.TestCase):
    """The rocm-smi backend end to end through the CLI, fake binary."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rocm = os.path.join(self.tmp.name, "rocm-smi")
        fixtures.write_fake_rocm_smi(self.rocm)

    def tearDown(self):
        self.tmp.cleanup()

    def test_backend_amd_renders_amd_devices(self):
        rc, out, _ = run_cli(["--backend", "amd", "-s", self.rocm,
                              "--once", "--no-ansi", "--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("GPU 0", out)
        self.assertIn("GPU 1", out)
        self.assertIn(fixtures.AMD_CARD_SERIES, out)

    def test_backend_amd_json_says_amd(self):
        rc, out, _ = run_cli(["--backend", "amd", "-s", self.rocm,
                              "--once", "--json", "--no-color"])
        self.assertEqual(rc, 0)
        record = json.loads(out.strip())
        self.assertEqual(record["backend"], "amd")
        self.assertEqual(len(record["devices"]), 2)
        names = [e["family"] for e in record["engines"]]
        self.assertIn("llama.cpp", names)

    def test_unknown_backend_is_rejected(self):
        rc, out, err = run_cli(["--backend", "cuda", "--once"])
        self.assertEqual(rc, 3)
        self.assertIn("unknown backend", out + err)

    def test_env_var_selects_the_backend(self):
        os.environ["LLMWATCH_BACKEND"] = "amd"
        try:
            rc, out, _ = run_cli(["-s", self.rocm, "--once", "--json", "--no-color"])
        finally:
            os.environ.pop("LLMWATCH_BACKEND", None)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.strip())["backend"], "amd")

    def test_amd_engines_come_through_the_same_pipeline(self):
        # The KFD process line names llama-server; engine detection keys off
        # the process name/cmdline, which for KFD rows is the name alone.
        rc, out, _ = run_cli(["--backend", "amd", "-s", self.rocm,
                              "--once", "--no-ansi", "--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("llama-server", out)


@unittest.skipIf(POSIX_ONLY, "reads /proc, so POSIX only")
class EngineEnrichmentTests(unittest.TestCase):
    """The LLM value-add end to end: a real process line becomes model info."""

    def test_a_live_process_reveals_quant_and_context(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = os.path.join(tmp.name, "strata")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write("#!" + sys.executable + "\nimport time\ntime.sleep(60)\n")
        os.chmod(script, 0o755)
        proc = subprocess.Popen([script, "--pack",
                                 "/packs/coder-iq1_m/Qwen3.8-IQ1_M-00001-of-00002.gguf",
                                 "--max-context", "131072", "--kv", "int8"])
        self.addCleanup(proc.terminate)

        gpu_one = "\r\n".join(ln for ln in fixtures.GPU_CSV.splitlines()
                              if fixtures.GPU_UUID_3060 in ln)
        proc_csv = "%d, %s, 5612, %s\r\n" % (proc.pid, fixtures.GPU_UUID_3060, script)
        smi = make_fake_smi(tmp.name, gpu_csv=gpu_one, proc_csv=proc_csv)

        rc, out, _ = run_cli(["-s", smi, "--once", "--no-ansi", "--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("strata", out)
        self.assertIn("IQ1_M", out)
        self.assertIn("ctx=131072", out)


@unittest.skipUnless(not POSIX_ONLY, "needs POSIX exec bits")
class LiveHostTests(unittest.TestCase):
    """Only runs where a real driver is installed; skipped elsewhere."""

    def test_real_smi_has_devices(self):
        rc, out, _ = run_cli(["--once", "--json", "--no-color"])
        if rc == 3:
            self.skipTest("no nvidia-smi on PATH")
        self.assertEqual(rc, 0)
        record = json.loads(out.strip())
        self.assertGreaterEqual(len(record["devices"]), 1)


if __name__ == "__main__":
    unittest.main()
