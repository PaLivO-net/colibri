"""Exercise end-token handling in the standalone text-prompt engine."""
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

from tests.test_qwen36_graph import VOCAB, write_fixture


class Qwen36CliEosTest(unittest.TestCase):
    def test_text_generation_stops_before_emitting_eos(self):
        engine = Path(__file__).resolve().parents[1] / (
            "qwen36.exe" if os.name == "nt" else "qwen36"
        )
        self.assertTrue(engine.is_file(), f"build the engine first: {engine}")
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "model"
            snap.mkdir()
            write_fixture(str(snap))
            prompt = Path(tmp) / "prompt.txt"
            prompt.write_text("Test", encoding="utf-8")
            dump = Path(tmp) / "logits.bin"
            env = {
                **os.environ,
                "SNAP": str(snap),
                "N_NEW": "8",
                "OMP_NUM_THREADS": "2",
                "COLI_NO_OMP_TUNE": "1",
                "COLI_LOOKUP": "0",
                "Q36_STOP_EOS": "1",
                "Q36_EOS": "-1",
                "NOSTREAM": "1",
                "COLI_TIMERS": "1",
                "DUMP": str(dump),
            }

            def run():
                return subprocess.run(
                    [str(engine), "0", "4", str(prompt)],
                    env=env, capture_output=True, text=True, check=True,
                )

            baseline = run()
            data = dump.read_bytes()
            self.assertEqual(len(data), 8 * VOCAB * 4)
            tokens = []
            for row in range(8):
                logits = struct.unpack_from(f"={VOCAB}f", data, row * VOCAB * 4)
                tokens.append(max(range(VOCAB), key=logits.__getitem__))
            self.assertIn("Generated (8 new tokens)", baseline.stderr)
            timing = re.search(
                r"\[timing\] generated=(\d+) ttft_s=([\d.]+) "
                r"decode_s=([\d.]+) decode_tokens=(\d+)", baseline.stderr)
            self.assertIsNotNone(timing)
            self.assertEqual((int(timing[1]), int(timing[4])), (8, 7))
            self.assertGreater(float(timing[3]), 0)
            self.assertIn("[timers] decode:", baseline.stderr)
            self.assertIn("[timers] prefill:", baseline.stderr)
            for phase in ("decode", "prefill"):
                self.assertRegex(
                    baseline.stderr,
                    rf"\[timers\] attention {phase} \(host ms(?:/token)?\): "
                    r"qkv [\d.]+ \| prepare [\d.]+ \| sparse-route [\d.]+"
                    r" \| gpu-attempt [\d.]+ \| cpu-window [\d.]+ \| cpu-full [\d.]+"
                    r" \| post [\d.]+ \| output-proj [\d.]+")
            env["COLI_TIMERS"] = "0"
            untimed = run()
            self.assertNotIn("[timers] attention ", untimed.stderr)
            self.assertEqual(dump.read_bytes(), data)
            env["COLI_TIMERS"] = "1"

            # Stop on the first token, then on the first token distinct from it.
            stop_index = next((i for i in range(1, len(tokens))
                               if tokens[i] != tokens[0]), None)
            self.assertIsNotNone(stop_index)
            for lookup in ("0", "1"):
                env["COLI_LOOKUP"] = lookup
                for index in (0, stop_index):
                    env["Q36_EOS"] = str(tokens[index])
                    for streaming in (False, True):
                        if streaming:
                            env.pop("NOSTREAM", None)
                        else:
                            env["NOSTREAM"] = "1"
                        result = run()
                        self.assertRegex(result.stderr, rf"Speed: .* for {index} tokens\)")
                        self.assertEqual(len(dump.read_bytes()), (index + 1) * VOCAB * 4)
                        if not streaming:
                            self.assertIn(f"Generated ({index} new tokens)", result.stderr)
                        elif index == 0:
                            self.assertEqual(result.stdout, "")

            env["Q36_EOS"] = str(tokens[0])
            env["Q36_STOP_EOS"] = "0"
            env["NOSTREAM"] = "1"
            self.assertIn("Generated (8 new tokens)", run().stderr)


if __name__ == "__main__":
    unittest.main()
