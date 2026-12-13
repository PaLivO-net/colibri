import contextlib
from array import array
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "tools/test_kolibri1_long.py"
spec = importlib.util.spec_from_file_location("kolibri_long", SCRIPT)
long_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(long_test)


class LongTestRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "model.gguf"
        self.model.touch()
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.kernel = long_test.KERNEL_MARKER
        self.gpu_marker = long_test.GPU_MARKER
        self.gpu_streaming = True
        self.prefill_marker = ""
        self.cpu_called = False
        self.gpu_called = False

    def run_logged(self, command, env, log):
        if log.name == "import.log":
            snap = self.artifacts / "model"
            snap.mkdir()
            (snap / "config.json").write_text(json.dumps({
                "model_type": "kolibri1", "vocab_size": 3,
                "max_position_embeddings": 8192, "sliding_window": 513,
                "indexer_top_k": 512, "indexer_candidate_block_size": 64,
                "indexer_candidate_top_k_blocks": 32,
            }))
        if log.name == "gpu-kernel.log":
            return self.kernel
        if log.name in ("cpu.log", "gpu.log"):
            self.cpu_called |= log.name == "cpu.log"
            self.gpu_called |= log.name == "gpu.log"
            with Path(env["DUMP"]).open("wb") as f:
                array("f", [0.0, 1.0, -1.0]).tofile(f)
            tokens = len((self.artifacts / "prompt.txt").read_text().split())
            if log.name == "gpu.log":
                tier_log = ""
                if self.gpu_streaming:
                    tier_log = (
                        "\n[qtier] CUDA VRAM expert tier active: 1 device(s), "
                        "4.00 MB/expert, copied as they pass\n"
                        "[qtier] resident 1/100 experts | uploads 4 | miss(CPU) 1 | q_skips 0\n"
                    )
                return f"[enc] prompt tokens: {tokens}\n{self.gpu_marker}{tier_log}{self.prefill_marker}"
            return f"[enc] prompt tokens: {tokens}\n"
        return ""

    def run_main(self, backend):
        with mock.patch.object(sys, "argv", ["test", str(self.model), "--backend", backend]), \
             mock.patch.object(long_test.tempfile, "mkdtemp", return_value=str(self.artifacts)), \
             mock.patch.object(long_test, "run_logged", side_effect=self.run_logged), \
             mock.patch.object(long_test, "token_count",
                               side_effect=lambda engine, snap, prompt, env: len(prompt.read_text().split())), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            long_test.main()
            return output.getvalue()

    def test_cpu_runs_long_prompt(self):
        output = self.run_main("cpu")
        self.assertTrue(self.cpu_called)
        self.assertFalse(self.gpu_called)
        self.assertIn("Sliding-window boundary crossed: yes", output)
        self.assertIn("Block-pool ranking reached: no", output)
        self.assertGreaterEqual(len((self.artifacts / "prompt.txt").read_text().split()), 640)

    def test_gpu_requires_kernel_and_actual_execution(self):
        output = self.run_main("cuda")
        self.assertTrue(self.cpu_called and self.gpu_called)
        self.assertIn("GPU sparse attention: used; streamed experts uploaded: 4", output)

    def test_gpu_requires_expert_streaming(self):
        self.gpu_streaming = False
        with self.assertRaisesRegex(RuntimeError, "expert streaming was not active"):
            self.run_main("cuda")

    def test_requested_cpu_prefill_must_be_observed(self):
        with mock.patch.dict(long_test.os.environ, {"Q36_KOLIBRI_CPU_PREFILL": "1"}):
            with self.assertRaisesRegex(RuntimeError, "batched CPU prefill was not observed"):
                self.run_main("cuda")

    def test_requested_cpu_prefill_with_marker_passes(self):
        self.prefill_marker = "Kolibri experimental prefill: batched CPU experts"
        with mock.patch.dict(long_test.os.environ, {"Q36_KOLIBRI_CPU_PREFILL": "1"}):
            output = self.run_main("cuda")
        self.assertIn("streamed experts uploaded: 4", output)

    def test_skipped_gpu_kernel_fails_before_inference(self):
        self.kernel = "Kolibri CUDA sparse attention: skipped (no device)"
        with self.assertRaisesRegex(RuntimeError, "skip is not a pass"):
            self.run_main("cuda")
        self.assertFalse(self.cpu_called)

    def test_cpu_fallback_is_not_gpu_success(self):
        self.gpu_marker = ""
        with self.assertRaisesRegex(RuntimeError, "CPU fallback is not a GPU pass"):
            self.run_main("cuda")
        self.assertTrue(self.gpu_called)

    def test_incomplete_or_nonfinite_logits_fail(self):
        path = self.root / "logits.bin"
        with path.open("wb") as f:
            array("f", [1.0, float("nan"), 2.0]).tofile(f)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            long_test.read_argmax(path, 3)
        with self.assertRaises(EOFError):
            long_test.read_argmax(path, 4)

    def test_incorrect_inference_prompt_count_fails(self):
        with self.assertRaisesRegex(RuntimeError, "expected 640"):
            long_test.check_prompt_count("[enc] prompt tokens: 639", 640)


if __name__ == "__main__":
    unittest.main()
