import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

if importlib.util.find_spec("psutil") is not None:
    import psutil  # type: ignore
else:
    psutil = None

OOM_KEYWORDS = [
    "out of memory",
    "cuda out of memory",
    "cudnn_status_alloc_failed",
    "std::bad_alloc",
    "memoryerror",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Safe launcher for stage1 retrieval benchmark with adaptive anti-OOM retries"
    )
    parser.add_argument("--mimic-iv-ecg-path", type=str, required=True)
    parser.add_argument("--ptbxl-path", type=str, default=None)
    parser.add_argument("--champan-path", type=str, default=None)
    parser.add_argument("--sph-path", type=str, default=None)
    parser.add_argument("--wfep", action="store_true", default=False)

    parser.add_argument("--baseline-model", type=str, default="coca_1dvit_baseline")
    parser.add_argument("--candidate-model", type=str, default="coca_ViT-B-32")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--initial-batch-size", type=int, default=64)
    parser.add_argument("--min-batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-workers", type=int, default=1)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--precision", type=str, default="amp", choices=["amp", "fp32", "bf16", "fp16"])

    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--variable-ecg-length", action="store_true", default=False)

    parser.add_argument("--max-train-steps-per-epoch", type=int, default=0)
    parser.add_argument("--max-eval-steps", type=int, default=1000)
    parser.add_argument("--output", type=str, default="./logs/stage1_benchmark/safe_full.json")

    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--memory-util-threshold", type=float, default=92.0,
                        help="Host RAM percent threshold; runner waits if above this value")
    parser.add_argument("--wait-seconds", type=int, default=15)

    return parser.parse_args()


def host_memory_percent() -> float:
    if psutil is None:
        return -1.0
    return float(psutil.virtual_memory().percent)


def wait_if_memory_high(threshold: float, wait_seconds: int):
    if psutil is None:
        return
    while True:
        mem_pct = host_memory_percent()
        if mem_pct < 0 or mem_pct < threshold:
            return
        print(f"[guard] Host RAM {mem_pct:.1f}% >= {threshold:.1f}%, waiting {wait_seconds}s...")
        time.sleep(wait_seconds)


def build_cmd(args, batch_size: int, workers: int) -> List[str]:
    cmd = [
        sys.executable,
        "-m",
        "training.stage1_retrieval_benchmark",
        "--mimic-iv-ecg-path", args.mimic_iv_ecg_path,
        "--baseline-model", args.baseline_model,
        "--candidate-model", args.candidate_model,
        "--epochs", str(args.epochs),
        "--batch-size", str(batch_size),
        "--workers", str(workers),
        "--lr", str(args.lr),
        "--wd", str(args.wd),
        "--precision", args.precision,
        "--sampling-rate", str(args.sampling_rate),
        "--duration", str(args.duration),
        "--max-train-steps-per-epoch", str(args.max_train_steps_per_epoch),
        "--max-eval-steps", str(args.max_eval_steps),
        "--output", args.output,
    ]

    if args.ptbxl_path:
        cmd += ["--ptbxl-path", args.ptbxl_path]
    if args.champan_path:
        cmd += ["--champan-path", args.champan_path]
    if args.sph_path:
        cmd += ["--sph-path", args.sph_path]
    if args.wfep:
        cmd += ["--wfep"]
    if args.variable_ecg_length:
        cmd += ["--variable-ecg-length"]

    return cmd


def run_once(cmd: List[str], workdir: Path) -> Tuple[int, str]:
    env = os.environ.copy()
    if "PYTORCH_CUDA_ALLOC_CONF" not in env:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"

    print("[run] " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    logs = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        logs.append(line)

    proc.wait()
    return proc.returncode, "".join(logs)


def contains_oom(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in OOM_KEYWORDS)


def main():
    args = parse_args()
    workdir = Path(__file__).resolve().parents[1]  # open_clip/

    batch_size = args.initial_batch_size
    workers = args.workers

    for attempt in range(1, args.max_retries + 1):
        wait_if_memory_high(args.memory_util_threshold, args.wait_seconds)
        print(f"\n[attempt {attempt}/{args.max_retries}] batch_size={batch_size}, workers={workers}")

        cmd = build_cmd(args, batch_size=batch_size, workers=workers)
        code, out = run_once(cmd, workdir=workdir)

        if code == 0:
            print("[ok] Benchmark completed successfully.")
            return

        if not contains_oom(out):
            print(f"[fail] Non-OOM failure (exit code {code}). Stop retrying.")
            sys.exit(code)

        print(f"[oom] Detected OOM (exit code {code}). Trying safer settings...")
        next_batch = max(args.min_batch_size, batch_size // 2)
        if next_batch < batch_size:
            batch_size = next_batch
            continue

        next_workers = max(args.min_workers, workers - 1)
        if next_workers < workers:
            workers = next_workers
            continue

        print("[fail] Reached min batch/workers and still OOM.")
        sys.exit(code)

    print("[fail] Exceeded max retries.")
    sys.exit(1)


if __name__ == "__main__":
    main()
