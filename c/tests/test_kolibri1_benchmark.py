import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    spec = importlib.util.spec_from_file_location("kolibri_benchmark", TOOLS / "benchmark_kolibri1.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
finally:
    sys.path.remove(str(TOOLS))


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "model.gguf"
        self.model.touch()
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.runs = []
        self.kernel = benchmark.KERNEL_MARKER
        self.include_timers = True
        self.include_mirror = True
        self.include_fuse_o = True
        self.warmstart_report = "[qtier] warmstart completed: 3/3 planned experts resident in VRAM\n"

    def run_logged(self, command, env, log):
        if log.name == "import.log":
            snap = self.artifacts / "model"
            snap.mkdir(exist_ok=True)
            (snap / "config.json").write_text(json.dumps({
                "model_type": "kolibri1", "max_position_embeddings": 8192,
            }))
        elif log.name == "gpu-kernel.log":
            return self.kernel
        elif log.name.startswith(("cpu-", "gpu-", "hybrid-")):
            mode = log.name.split("-")[0]
            self.runs.append((mode, env.copy(), log.name))
            result = "[enc] prompt tokens: 650\n[timing] generated=4 ttft_s=2.000000 decode_s=1.500000 decode_tokens=3\n"
            if mode != "cpu":
                result += (f"{benchmark.GPU_MARKER}\n"
                           "[qtier] CUDA VRAM expert tier active: 1 device(s)\n"
                           "[qtier] resident 1/100 experts | uploads 4 | miss(CPU) 5 | q_skips 0\n"
                           "[qtier] decode VRAM hit rate: 50.0 % (5 hits, 5 misses after the prefill)\n")
                if env["QT_NO_WARMSTART"] == "0":
                    result += self.warmstart_report
                if env.get("COLI_KOLIBRI_GPU_KV") == "1" and self.include_mirror:
                    result += "[CUDA] Kolibri decode uses experimental GPU KV mirror\n"
                if env.get("COLI_KOLIBRI_GPU_ROUTE") == "1":
                    result += "[CUDA] Kolibri sparse route scoring on GPU; exact top-k remains on CPU\n"
                if env.get("COLI_KOLIBRI_GPU_FUSE_O") == "1" and self.include_fuse_o:
                    result += "[CUDA] Kolibri sparse attention + o_proj fused on GPU\n"
            if mode == "hybrid":
                result += "Kolibri experimental prefill: batched CPU experts\n"
            if env.get("COLI_TIMERS") == "1" and self.include_timers:
                result += ("[timers] decode: 3 tokens  (shared/router are subsets of moe_total)\n"
                           "[timers]   moe_total      600.0 ms  200.00 ms/token\n"
                           "[timers]   qtier: issue 1.00 | cpu-miss 2.00 | shared 3.00 | take 4.00 ms/token\n"
                           "[timers] prefill: 650 tokens  dn=0 attn=10 moe=100(sh=0 rt=1) head=1 ms\n"
                           "[timers] attention decode (host ms/token): qkv 1.00 | prepare 2.00 | sparse-route 3.00"
                           " | gpu-attempt 4.00 | cpu-window 5.00 | cpu-full 6.00 | post 7.00 | output-proj 8.00\n"
                           "[timers] attention prefill (host ms): qkv 1.00 | prepare 2.00 | sparse-route 3.00"
                           " | gpu-attempt 4.00 | cpu-window 5.00 | cpu-full 6.00 | post 7.00 | output-proj 8.00\n"
                           "[timers] attention decode gpu-attempt detail (host ms/token): pack 1.00 | gpu-call 2.00 (3 batches)\n"
                           "[timers] attention decode gpu-call breakdown (host ms/token): setup 0.10 | upload 0.20 | launch 0.30 | download+wait 1.40 (3/3 batches)\n")
            return result
        return ""

    def run_main(self, *extra):
        with mock.patch.object(sys, "argv", ["benchmark", str(self.model), "--backend", "cuda",
                                            "--new-tokens", "4", "--repeats", "3", *extra]), \
             mock.patch.object(benchmark.tempfile, "mkdtemp", return_value=str(self.artifacts)), \
             mock.patch.object(benchmark, "run_logged", side_effect=self.run_logged), \
             mock.patch.object(benchmark, "make_prompt", return_value=650), \
             mock.patch.dict(os.environ, {"COLI_PLACE": "experts=cpu", "Q36_KOLIBRI_CPU_PREFILL": "1",
                                         "DUMP": "unwanted.bin", "COLI_DFLASH": "draft",
                                         "COLI_OMP_TEAM_AUTO": "1"}), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            benchmark.main()
            return output.getvalue()

    def test_interleaved_runs_and_results(self):
        output = self.run_main()
        self.assertEqual([r[0] for r in self.runs],
                         ["cpu", "gpu", "hybrid", "gpu", "hybrid", "cpu",
                          "hybrid", "cpu", "gpu"])
        for mode, env, _ in self.runs:
            self.assertEqual(env["N_NEW"], "4")
            self.assertEqual(env["COLI_CUDA"], "0" if mode == "cpu" else "1")
            self.assertEqual(env["Q36_KOLIBRI_CPU_PREFILL"], "1" if mode == "hybrid" else "0")
            self.assertEqual(env["Q36_STOP_EOS"], "0")
            self.assertEqual(env["COLI_LOOKUP"], "0")
            self.assertEqual(env["CACHE_ROUTE"], "0")
            self.assertNotIn("COLI_PLACE", env)
            self.assertNotIn("COLI_DFLASH", env)
            self.assertNotIn("DUMP", env)
        self.assertIn("cpu: TTFT 2.000s; decode 2.00 tok/s", output)
        self.assertIn("GPU expert hits/misses 5/5", output)
        self.assertEqual(len({r[2] for r in self.runs}), 9)

    def test_profile_and_fixed_threads_apply_to_all_modes(self):
        output = self.run_main("--profile", "--threads", "4")
        for _, env, _ in self.runs:
            self.assertEqual(env["COLI_TIMERS"], "1")
            self.assertEqual(env["OMP_NUM_THREADS"], "4")
            self.assertEqual(env["OMP_DYNAMIC"], "FALSE")
            self.assertEqual(env["COLI_OMP_PROBE"], "0")
            self.assertNotIn("COLI_OMP_TEAM_AUTO", env)
            self.assertNotIn("COLI_CUDA_PROFILE", env)
        self.assertEqual(output.count("[timers] decode:"), 9)
        self.assertEqual(output.count("[timers] prefill:"), 9)
        self.assertIn("[timers]   qtier: issue", output)
        self.assertIn("cpu-miss 2.00 | shared 3.00", output)
        self.assertEqual(output.count("[timers] attention decode (host ms/token):"), 9)
        self.assertEqual(output.count("[timers] attention prefill (host ms):"), 9)
        self.assertEqual(output.count("gpu-attempt detail"), 9)
        self.assertEqual(output.count("gpu-call breakdown"), 9)
        self.assertIn("not a complete GPU kernel/transfer profile", output)

    def test_compare_warmstart_interleaves_modes_and_verifies_residency(self):
        output = self.run_main("--compare-warmstart", "--repeats", "2")
        self.assertEqual([r[2] for r in self.runs], [
            "cpu-1.log", "gpu-cold-1.log", "gpu-warm-1.log",
            "hybrid-cold-1.log", "hybrid-warm-1.log",
            "gpu-cold-2.log", "gpu-warm-2.log", "hybrid-cold-2.log",
            "hybrid-warm-2.log", "cpu-2.log"])
        for _, env, name in self.runs:
            self.assertEqual(env["QT_NO_WARMSTART"], "0" if "-warm-" in name else "1")
            self.assertNotIn("HEAT_FILE", env)
        self.assertIn("gpu-warm: TTFT 2.000s; decode 2.00 tok/s", output)
        self.assertIn("warmstart experts 3/3", output)
        self.assertIn("warmstart are excluded from TTFT", output)

    def test_compare_warmstart_rejects_missing_or_incomplete_uploads(self):
        for report in ("", "[qtier] warmstart completed: 0/0 planned experts resident in VRAM\n",
                       "[qtier] warmstart completed: 2/3 planned experts resident in VRAM\n"):
            with self.subTest(report=report):
                self.warmstart_report = report
                self.runs.clear()
                with self.assertRaisesRegex(RuntimeError, "warmstart did not load all planned experts"):
                    self.run_main("--compare-warmstart", "--repeats", "1")

    def test_requested_gpu_kv_mirror_runs(self):
        with mock.patch.dict(os.environ, {"COLI_KOLIBRI_GPU_KV": "1"}):
            output = self.run_main("--repeats", "1")
        self.assertIn("gpu run 1:", output)

    def test_requested_gpu_kv_mirror_must_activate(self):
        self.include_mirror = False
        with mock.patch.dict(os.environ, {"COLI_KOLIBRI_GPU_KV": "1"}), \
             self.assertRaisesRegex(RuntimeError, "requested GPU KV mirror did not activate"):
            self.run_main("--repeats", "1")

    def test_requested_gpu_route_scoring_must_activate(self):
        with mock.patch.dict(os.environ, {"COLI_KOLIBRI_GPU_ROUTE": "1"}):
            output = self.run_main("--repeats", "1")
        self.assertIn("gpu run 1:", output)

    def test_requested_gpu_attention_projection_fusion_runs(self):
        with mock.patch.dict(os.environ, {"COLI_KOLIBRI_GPU_FUSE_O": "1"}):
            output = self.run_main("--repeats", "1")
        self.assertIn("gpu run 1:", output)

    def test_requested_gpu_attention_projection_fusion_must_activate(self):
        self.include_fuse_o = False
        with mock.patch.dict(os.environ, {"COLI_KOLIBRI_GPU_FUSE_O": "1"}), \
             self.assertRaisesRegex(RuntimeError, "requested GPU attention/o_proj fusion did not activate"):
            self.run_main("--repeats", "1")

    def test_missing_requested_profile_fails(self):
        self.include_timers = False
        with self.assertRaisesRegex(RuntimeError, "phase timing report is missing"):
            self.run_main("--profile")

    def test_incomplete_attention_detail_fails(self):
        log = "[timers] decode:\n[timers] prefill:\n[timers] attention decode (host ms/token): qkv 1.0\n"
        with self.assertRaisesRegex(RuntimeError, "phase timing report is missing"):
            benchmark.profile_lines(log, "cpu")

    def test_invalid_threads_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_main("--threads", "0")

    def test_kernel_skip_fails_before_inference(self):
        self.kernel = "skipped"
        with self.assertRaisesRegex(RuntimeError, "skip is not a pass"):
            self.run_main()
        self.assertFalse(self.runs)

    def test_incomplete_or_invalid_results_fail(self):
        prompt = "[enc] prompt tokens: 650\n"
        for timing in ("", "[timing] generated=1 ttft_s=2.0 decode_s=1.0 decode_tokens=0",
                       "[timing] generated=4 ttft_s=2.0 decode_s=0.0 decode_tokens=3",
                       "[timing] generated=4 ttft_s=2.0 decode_s=1.0 decode_tokens=4"):
            with self.subTest(timing=timing), self.assertRaises(RuntimeError):
                benchmark.parse_result(prompt + timing, "cpu", 650, 4)

    def test_gpu_fallback_and_missing_stats_fail(self):
        log = "[enc] prompt tokens: 650\n[timing] generated=4 ttft_s=2.0 decode_s=1.0 decode_tokens=3\n"
        with self.assertRaisesRegex(RuntimeError, "GPU sparse attention"):
            benchmark.parse_result(log, "gpu", 650, 4)
        log += benchmark.GPU_MARKER + "\n[qtier] CUDA VRAM expert tier active:\n"
        with self.assertRaisesRegex(RuntimeError, "statistics missing"):
            benchmark.parse_result(log, "gpu", 650, 4)
        log += "[qtier] decode VRAM hit rate: 0.0 % (0 hits, 0 misses after the prefill)\n"
        with self.assertRaisesRegex(RuntimeError, "batched CPU prefill"):
            benchmark.parse_result(log, "hybrid", 650, 4)
        with self.assertRaisesRegex(RuntimeError, "upload statistics missing"):
            benchmark.parse_result(log, "gpu", 650, 4)


if __name__ == "__main__":
    unittest.main()
