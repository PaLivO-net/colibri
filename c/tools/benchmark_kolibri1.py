#!/usr/bin/env python3
"""Compare CPU, CUDA/HIP and hybrid Kolibri prefill and decode."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile

from test_kolibri1_long import (
    C_DIR, GPU_MARKER, KERNEL_MARKER, check_prompt_count, make_prompt, run_logged,
)


TIMING = re.compile(
    r"\[timing\] generated=(\d+) ttft_s=([\d.]+) "
    r"decode_s=([\d.]+) decode_tokens=(\d+)"
)
DECODE_HITS = re.compile(
    r"\[qtier\] decode VRAM hit rate: [\d.]+ % \((\d+) hits, (\d+) misses after the prefill\)"
)
UPLOADS = re.compile(r"\[qtier\] resident \d+/\d+ experts \| uploads (\d+)")
WARMSTART = re.compile(r"\[qtier\] warmstart completed: (\d+)/(\d+) planned experts resident in VRAM")


def parse_result(log, mode, prompt_tokens, requested):
    check_prompt_count(log, prompt_tokens)
    match = TIMING.search(log)
    if not match:
        raise RuntimeError(f"{mode}: no usable generation timing in log")
    generated, ttft, decode_seconds, decode_tokens = (
        int(match[1]), float(match[2]), float(match[3]), int(match[4])
    )
    if (generated != requested or decode_tokens != generated - 1 or
            not math.isfinite(ttft) or ttft < 0 or
            not math.isfinite(decode_seconds) or decode_seconds <= 0):
        raise RuntimeError(f"{mode}: incomplete or invalid generation timing")
    hits = None
    if mode != "cpu":
        if GPU_MARKER not in log:
            raise RuntimeError(f"{mode}: GPU sparse attention was not observed")
        if "[qtier] CUDA VRAM expert tier active:" not in log:
            raise RuntimeError(f"{mode}: CUDA/HIP expert tier was not active")
        if mode == "hybrid" and "Kolibri experimental prefill: batched CPU experts" not in log:
            raise RuntimeError("hybrid: batched CPU prefill was not observed")
        stats = DECODE_HITS.search(log)
        if not stats:
            raise RuntimeError(f"{mode}: decode expert statistics missing")
        uploads = UPLOADS.search(log)
        if not uploads:
            raise RuntimeError(f"{mode}: expert upload statistics missing")
        hits = (int(stats[1]), int(stats[2]), int(uploads[1]))
    return ttft, decode_seconds, decode_tokens, hits


def profile_lines(log, mode):
    lines = [line for line in log.splitlines()
             if line.startswith("[timers]") and not line.startswith("[timers] window:")]
    required = ("[timers] decode:", "[timers] prefill:",
                "[timers] attention decode (host ", "[timers] attention prefill (host ")
    if not all(any(line.startswith(prefix) for line in lines) for prefix in required):
        raise RuntimeError(f"{mode}: requested phase timing report is missing")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Kolibri GGUF")
    parser.add_argument("--backend", choices=("cuda", "hip"), required=True)
    parser.add_argument("--min-tokens", type=int, default=640)
    parser.add_argument("--new-tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true",
                        help="report engine phase and GPU-tier wait timers (not a CUDA timeline)")
    parser.add_argument("--threads", type=int, help="fix the OpenMP thread count for all runs")
    parser.add_argument("--compare-warmstart", action="store_true",
                        help="compare GPU and hybrid runs with and without preloaded experts")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux or WSL is required")
    if not args.model.is_file():
        parser.error(f"model file does not exist: {args.model}")
    if args.min_tokens < 137 or args.new_tokens < 2 or args.repeats < 1:
        parser.error("--min-tokens must be >= 137, --new-tokens >= 2 and --repeats >= 1")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.min_tokens + args.new_tokens > 262144:
        parser.error("prompt and generation exceed the engine context limit")

    work = Path(tempfile.mkdtemp(prefix="kolibri-benchmark-"))
    print(f"Test artifacts: {work}", flush=True)
    env = os.environ.copy()
    for key in ("GGUF_CHECK", "GGUF_IGNORE_UNUSED", "SERVE", "TOK_ONLY", "TOK",
                "Q36_EOS", "DUMP", "OPENAI", "DUMP_LAYERS", "COLI_PLACE",
                "COLI_DFLASH", "Q36_MMPROJ", "HEAT_FILE", "COLI_LOOKUP_FORCE",
                "COLI_CUDA_PROFILE"):
        env.pop(key, None)
    env.update({"COLI_VULKAN": "0", "COLI_METAL": "0", "COLI_LOOKUP": "0",
                "Q36_MTP": "0", "Q36_STOP_EOS": "0", "NOSTREAM": "1",
                "QT_NO_WARMSTART": "1", "CACHE_ROUTE": "0"})
    if args.profile:
        env["COLI_TIMERS"] = "1"
    if args.threads is not None:
        env.pop("COLI_OMP_TEAM_AUTO", None)
        env.update({"OMP_NUM_THREADS": str(args.threads), "OMP_DYNAMIC": "FALSE",
                    "COLI_OMP_PROBE": "0"})
    build = ["make", "-C", str(C_DIR), f"CUDA={int(args.backend == 'cuda')}",
             f"HIP={int(args.backend == 'hip')}"]
    run_logged(build + ["qwen36", "tests/test_kolibri1_kernels"], env, work / "build.log")
    run_logged([str(C_DIR / "tests/test_kolibri1_kernels")], env, work / "kernels.log")
    kernel_log = run_logged(build + ["cuda-kolibri1-check"], env, work / "gpu-kernel.log")
    if KERNEL_MARKER not in kernel_log:
        raise RuntimeError("GPU kernel test did not run successfully (a skip is not a pass)")

    snap = work / "model"
    run_logged([sys.executable, str(C_DIR / "tools/gguf_import.py"),
                str(args.model.resolve()), str(snap), "--mode", "link"], env, work / "import.log")
    config = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "kolibri1":
        raise RuntimeError("the imported model is not Kolibri-1")
    max_context = min(int(config["max_position_embeddings"]), 262144)
    if args.min_tokens + args.new_tokens > max_context:
        raise RuntimeError(f"minimum prompt and generation exceed model limit {max_context}")
    engine, prompt = C_DIR / "qwen36", work / "prompt.txt"
    tokens = make_prompt(engine, snap, prompt, env, args.min_tokens)
    if tokens + args.new_tokens > max_context:
        raise RuntimeError(f"{tokens} prompt tokens + {args.new_tokens} new tokens exceed model limit {max_context}")

    env.update({"SNAP": str(snap), "N_NEW": str(args.new_tokens),
                "Q36_MAXT": str(max(8192, tokens + args.new_tokens))})
    print(f"\nPrompt: {tokens} tokens; output: {args.new_tokens} tokens; "
          f"repeats: {args.repeats}. EOS stopping and speculative decoding disabled.", flush=True)
    if args.compare_warmstart:
        print("Every run starts a new process; warm runs preload experts in VRAM without heat history. "
              "OS file cache may remain warm; model loading and warmstart are excluded from TTFT.", flush=True)
    else:
        print("Every run starts a new process with VRAM warmstart disabled; OS file cache may remain warm.", flush=True)
    if args.threads is not None:
        print(f"OpenMP threads: {args.threads} per run.", flush=True)
    if args.profile:
        print("Phase timers enabled: host elapsed times, not a complete GPU kernel/transfer profile.", flush=True)
    modes = ([("cpu", "cpu", False), ("gpu-cold", "gpu", False),
              ("gpu-warm", "gpu", True), ("hybrid-cold", "hybrid", False),
              ("hybrid-warm", "hybrid", True)] if args.compare_warmstart else
             [(mode, mode, False) for mode in ("cpu", "gpu", "hybrid")])
    results = {label: [] for label, _, _ in modes}
    for repetition in range(args.repeats):
        order = modes[repetition % len(modes):] + modes[:repetition % len(modes)]
        for label, mode, warm in order:
            run_env = {**env, "COLI_CUDA": "0" if mode == "cpu" else "1",
                       "Q36_KOLIBRI_CPU_PREFILL": "1" if mode == "hybrid" else "0",
                       "QT_NO_WARMSTART": "0" if warm else "1"}
            log_path = work / f"{label}-{repetition + 1}.log"
            log = run_logged([str(engine), "0", "4", str(prompt)], run_env, log_path)
            if warm:
                match = WARMSTART.search(log)
                if not match or int(match[1]) == 0 or int(match[1]) != int(match[2]):
                    raise RuntimeError(f"{label}: warmstart did not load all planned experts; see {log_path}")
            if (mode != "cpu" and run_env.get("COLI_KOLIBRI_GPU_KV") == "1"
                    and ("[CUDA] Kolibri decode uses experimental GPU KV mirror" not in log
                         or "[CUDA] Kolibri GPU KV mirror unavailable;" in log)):
                raise RuntimeError(f"{mode}: requested GPU KV mirror did not activate; see {log_path}")
            if (mode != "cpu" and run_env.get("COLI_KOLIBRI_GPU_ROUTE") == "1"
                    and "[CUDA] Kolibri sparse route scoring on GPU;" not in log):
                raise RuntimeError(f"{mode}: requested GPU sparse route scoring did not activate; see {log_path}")
            if (mode != "cpu" and run_env.get("COLI_KOLIBRI_GPU_FUSE_O") == "1"
                    and "[CUDA] Kolibri sparse attention + o_proj fused on GPU" not in log):
                raise RuntimeError(f"{mode}: requested GPU attention/o_proj fusion did not activate; see {log_path}")
            result = parse_result(log, mode, tokens, args.new_tokens)
            results[label].append(result)
            ttft, seconds, count, hits = result
            print(f"{label} run {repetition + 1}: TTFT {ttft:.3f}s; "
                  f"decode {count / seconds:.2f} tok/s ({count} tokens in {seconds:.3f}s)"
                  + (f"; GPU expert hits/misses {hits[0]}/{hits[1]}, uploads {hits[2]}" if hits else "")
                  + (f"; warmstart experts {match[1]}/{match[2]}" if warm else ""), flush=True)
            if args.profile:
                print("\n".join(profile_lines(log, mode)), flush=True)

    print("\nMedians (TTFT includes prompt processing; decode excludes the first token):")
    for label, runs in results.items():
        ttft = statistics.median(r[0] for r in runs)
        rate = statistics.median(r[2] / r[1] for r in runs)
        print(f"{label}: TTFT {ttft:.3f}s; decode {rate:.2f} tok/s")
    print(f"Logs and prompt: {work}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
