import unittest

from tests import fixtures
from llmwatch import engine
from llmwatch import sources as _sources


class FamilyTests(unittest.TestCase):
    def test_strata(self):
        self.assertEqual(engine.family_of(fixtures.STRATA_CMDLINE), "strata")

    def test_llama_cpp(self):
        self.assertEqual(engine.family_of(fixtures.LLAMA_CMDLINE), "llama.cpp")

    def test_vllm(self):
        self.assertEqual(engine.family_of(fixtures.VLLM_CMDLINE), "vllm")

    def test_non_engines_are_ignored(self):
        for cmd in fixtures.NOT_ENGINES:
            self.assertIsNone(engine.family_of(cmd), cmd)

    def test_longest_match_wins(self):
        # ollama_llama_server contains both "ollama" and "llama-server"-ish text
        self.assertEqual(engine.family_of("/usr/bin/ollama_llama_server --m 1"), "ollama")


class CmdlineParsingTests(unittest.TestCase):
    def need(self, eng):
        if eng is None:
            self.fail("expected an engine for this command line")
        return eng

    def test_strata_recovers_pack_quant_and_context(self):
        eng = self.need(engine.parse_cmdline(999999901, fixtures.STRATA_CMDLINE))
        self.assertEqual(eng.family, "strata")
        self.assertIn("coder-iq1_m", eng.pack)
        self.assertEqual(eng.quant, "IQ1_M")
        self.assertEqual(eng.ctx, "131072")

    def test_llama_recovers_model_ctx_and_split(self):
        eng = engine.parse_cmdline(1, fixtures.LLAMA_CMDLINE)
        self.assertIn("Q4_K_M", eng.model)
        self.assertEqual(eng.quant, "Q4_K_M")
        self.assertEqual(eng.ctx, "32768")
        self.assertEqual(eng.split, "1,1")

    def test_flag_with_equals_form(self):
        eng = engine.parse_cmdline(2, "llama-server --model=/m/model.gguf --ctx-size=4096")
        self.assertEqual(eng.model, "/m/model.gguf")
        self.assertEqual(eng.ctx, "4096")

    def test_flags_stop_at_the_next_flag(self):
        eng = engine.parse_cmdline(3, "llama-server -m --host 127.0.0.1")
        self.assertEqual(eng.model, "")

    def test_returns_none_for_unrelated_process(self):
        self.assertIsNone(engine.parse_cmdline(4, fixtures.NOT_ENGINES[0]))

    def test_label_and_tags(self):
        eng = engine.parse_cmdline(1, fixtures.LLAMA_CMDLINE)
        self.assertIn("llama.cpp", eng.label)
        self.assertIn("Q4_K_M", eng.tags)
        self.assertIn("ctx 32768", eng.tags)


class GroupingTests(unittest.TestCase):
    def setUp(self):
        self.procs = _sources.parse_processes(fixtures.PROC_CSV)
        self.index_by_uuid = {
            fixtures.GPU_UUID_3060: "GPU 0",
            fixtures.GPU_UUID_2070: "GPU 1",
            fixtures.GPU_UUID_5070: "GPU 2",
        }

    def test_one_process_owns_three_gpus(self):
        cmdlines = {999999901: fixtures.STRATA_CMDLINE}
        engines = engine.group_by_pid(self.procs, cmdlines, self.index_by_uuid)
        self.assertEqual(len(engines), 1)
        self.assertEqual(engines[0].pid, 999999901)
        self.assertEqual(engines[0].device_indices, ["GPU 0", "GPU 1", "GPU 2"])
        self.assertEqual(engines[0].used_mib, 5612 + 3221 + 2190)

    def test_unknown_uuid_does_not_create_phantom_device(self):
        cmdlines = {999999901: fixtures.STRATA_CMDLINE}
        engines = engine.group_by_pid(self.procs, cmdlines, {})
        self.assertEqual(engines[0].device_indices, [])

    def test_non_engine_processes_are_dropped(self):
        engines = engine.group_by_pid(self.procs, {}, self.index_by_uuid)
        families = {e.family for e in engines}
        self.assertNotIn("", families)
        self.assertTrue(all(e.family for e in engines))

    def test_falls_back_to_process_name_when_cmdline_missing(self):
        engines = engine.group_by_pid(self.procs[:1], {}, self.index_by_uuid)
        self.assertEqual(engines[0].family, "strata")
        self.assertEqual(engines[0].device_indices, ["GPU 0"])


if __name__ == "__main__":
    unittest.main()
