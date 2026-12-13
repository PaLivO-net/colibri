#!/usr/bin/env python3
"""Long-context CPU and optional CUDA/HIP smoke test for a local Kolibri GGUF."""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


C_DIR = Path(__file__).resolve().parent.parent
GPU_MARKER = "Kolibri sparse attention core on GPU"
KERNEL_MARKER = "Kolibri CUDA sparse attention: OK"


def run_logged(command, env, log):
    print(f"\nRunning: {' '.join(map(str, command))}", flush=True)
    print(f"Log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(command, cwd=C_DIR, env=env, stdout=output,
                                stderr=subprocess.STDOUT, check=False)
    text = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {log}\n"
                           + "\n".join(text.splitlines()[-20:]))
    return text


def token_count(engine, snap, prompt, env):
    test_env = {**env, "SNAP": str(snap), "TOK_ONLY": "1", "COLI_CUDA": "0"}
    result = subprocess.run([str(engine), "0", "4", str(prompt)], cwd=C_DIR,
                            env=test_env, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"tokenizer failed:\n{result.stderr}")
    tokens = result.stdout.split()
    if not tokens or any(not token.isdigit() for token in tokens):
        raise RuntimeError(f"unexpected tokenizer output: {result.stdout[:300]!r}")
    return len(tokens)


def make_prompt(engine, snap, prompt, env, minimum):
    paragraph = ("Kolibris sind kleine Voegel. Sie schweben vor Blueten und trinken Nektar. "
                 "Ihre Fluegel bewegen sich schnell, waehrend sie nach Nahrung suchen.\n")
    suffix = "\nFasse die wichtigsten Eigenschaften von Kolibris in einem Satz zusammen.\n"
    low, repeats = 0, 1

    def count_for(repeats):
        prompt.write_text(paragraph * repeats + suffix, encoding="utf-8")
        return token_count(engine, snap, prompt, env)

    while count_for(repeats) < minimum:
        low = repeats
        repeats *= 2
        if repeats > minimum * 4:
            raise RuntimeError("could not construct a prompt with enough tokens")
    while repeats - low > 1:
        mid = (low + repeats) // 2
        if count_for(mid) >= minimum:
            repeats = mid
        else:
            low = mid
    return count_for(repeats)


def read_argmax(path, vocab):
    values = array("f")
    with path.open("rb") as f:
        values.fromfile(f, vocab)
        if f.read(1):
            raise RuntimeError(f"{path} contains more than one logits row")
    if len(values) != vocab or not all(math.isfinite(x) for x in values):
        raise RuntimeError(f"{path} has incomplete or non-finite logits")
    return max(range(vocab), key=values.__getitem__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to a local Kolibri GGUF")
    parser.add_argument("--backend", choices=("cpu", "cuda", "hip"), default="cpu",
                        help="CPU only, or CPU plus NVIDIA CUDA / AMD HIP (default: cpu)")
    parser.add_argument("--min-tokens", type=int, default=640,
                        help="minimum prompt tokens (default: 640; minimum allowed: 137)")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("this test currently supports Linux and Windows via WSL")
    if not args.model.is_file():
        parser.error(f"model file does not exist: {args.model}")
    if args.min_tokens < 137 or args.min_tokens >= 262144:
        parser.error("--min-tokens must be between 137 and 262143")

    model = args.model.resolve()
    work = Path(tempfile.mkdtemp(prefix="kolibri-long-test-"))
    print(f"Test artifacts: {work}", flush=True)
    env = os.environ.copy()
    for key in ("GGUF_CHECK", "GGUF_IGNORE_UNUSED", "SERVE", "TOK_ONLY", "TOK",
                "Q36_EOS", "DUMP", "OPENAI", "DUMP_LAYERS", "NOSTREAM",
                "COLI_PLACE"):
        env.pop(key, None)
    env.update({"COLI_VULKAN": "0", "COLI_METAL": "0",
                "COLI_LOOKUP": "0"})
    build = ["make", "-C", str(C_DIR), "CUDA=0", "HIP=0"]
    if args.backend == "cuda":
        build[3] = "CUDA=1"
    elif args.backend == "hip":
        build[4] = "HIP=1"
    run_logged(build + ["qwen36", "tests/test_kolibri1_kernels"],
               env, work / "build.log")
    run_logged([str(C_DIR / "tests/test_kolibri1_kernels")],
               env, work / "kernels.log")
    if args.backend != "cpu":
        kernel_log = run_logged(build + ["cuda-kolibri1-check"], env,
                                work / "gpu-kernel.log")
        if KERNEL_MARKER not in kernel_log:
            raise RuntimeError("GPU kernel test did not run successfully (a skip is not a pass)")

    snap = work / "model"
    run_logged([sys.executable, str(C_DIR / "tools/gguf_import.py"),
                str(model), str(snap), "--mode", "link"], env, work / "import.log")
    config = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "kolibri1":
        raise RuntimeError("the imported model is not Kolibri-1")
    max_context = min(int(config["max_position_embeddings"]), 262144)
    if args.min_tokens + 1 > max_context:
        raise RuntimeError(f"minimum prompt length exceeds the model limit of {max_context}")
    engine = C_DIR / "qwen36"
    prompt = work / "prompt.txt"
    tokens = make_prompt(engine, snap, prompt, env, args.min_tokens)
    if tokens + 1 > max_context:
        raise RuntimeError(f"prompt has {tokens} tokens but the model limit is {max_context}")
    topk = int(config["indexer_top_k"])
    pool = (int(config["indexer_candidate_block_size"]) *
            int(config["indexer_candidate_top_k_blocks"]))
    window = int(config["sliding_window"])
    print(f"\nPrompt: {tokens} tokens; sliding window: {window}; "
          f"routing top-k: {topk}; candidate pool: {pool} tokens", flush=True)
    print(f"Sliding-window boundary crossed: {'yes' if tokens > window else 'no'}")
    print(f"Enough positions to potentially exceed routing top-k: "
          f"{'yes' if tokens > topk + 136 else 'no'} "
          "(pool selection can limit the actual candidates)")
    print(f"Block-pool ranking reached: {'yes' if tokens > pool else 'no'}", flush=True)

    base = {**env, "SNAP": str(snap), "N_NEW": "1",
            "Q36_MAXT": str(max(8192, tokens + 1))}
    cpu_env = {**base, "COLI_CUDA": "0", "DUMP": str(work / "cpu-logits.bin")}
    cpu_log = run_logged([str(engine), "0", "4", str(prompt)], cpu_env, work / "cpu.log")
    check_prompt_count(cpu_log, tokens)
    cpu_top = read_argmax(work / "cpu-logits.bin", int(config["vocab_size"]))
    print(f"CPU long-context inference: OK; first generated token ID: {cpu_top}", flush=True)

    if args.backend != "cpu":
        gpu_env = {**base, "COLI_CUDA": "1", "QT_NO_WARMSTART": "1",
                   "DUMP": str(work / "gpu-logits.bin")}
        gpu_log = run_logged([str(engine), "0", "4", str(prompt)], gpu_env, work / "gpu.log")
        check_prompt_count(gpu_log, tokens)
        if GPU_MARKER not in gpu_log:
            raise RuntimeError("GPU sparse attention was not observed; CPU fallback is not a GPU pass")
        if (env.get("Q36_KOLIBRI_CPU_PREFILL") == "1" and
                "Kolibri experimental prefill: batched CPU experts" not in gpu_log):
            raise RuntimeError("requested batched CPU prefill was not observed; see gpu.log")
        if ("[qtier] CUDA VRAM expert tier active:" not in gpu_log or
                "copied as they pass" not in gpu_log):
            raise RuntimeError("CUDA expert streaming was not active; see gpu.log")
        uploads = re.search(r"\[qtier\] resident \d+/\d+ experts \| uploads (\d+)", gpu_log)
        if not uploads or int(uploads.group(1)) < 1:
            raise RuntimeError("CUDA expert tier reported no streamed expert uploads; see gpu.log")
        gpu_top = read_argmax(work / "gpu-logits.bin", int(config["vocab_size"]))
        print(f"GPU sparse attention: used; streamed experts uploaded: {uploads.group(1)}; "
              f"first token ID: {gpu_top}")
        print(f"CPU/GPU first token: {'same' if cpu_top == gpu_top else 'different'} "
              "(informational; a token match alone does not establish numerical equivalence)")
    print(f"Completed. Logs and prompt: {work}", flush=True)


def check_prompt_count(log, expected):
    match = re.search(r"\[enc\] prompt tokens: (\d+)", log)
    if not match or int(match.group(1)) != expected:
        raise RuntimeError(f"inference log does not confirm the expected {expected} prompt tokens")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
