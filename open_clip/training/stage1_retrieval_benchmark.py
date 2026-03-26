import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import optim

from open_clip import create_model_and_transforms, get_input_dtype, get_tokenizer
from training.data import get_data
from training.precision import get_autocast
from training.train import get_clip_metrics


@dataclass
class RunResult:
    model_name: str
    epochs: int
    train_loss: float
    test_mimic_metrics: Dict[str, float]
    peak_train_mem_mb: Optional[float]
    peak_eval_mem_mb: Optional[float]
    elapsed_sec: float


def _build_data_args(cli_args, batch_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        mimic_iv_ecg_path=cli_args.mimic_iv_ecg_path,
        ptbxl_path=cli_args.ptbxl_path,
        cpsc2018_path=None,
        champan_path=cli_args.champan_path,
        sph_path=cli_args.sph_path,
        sampling_rate=cli_args.sampling_rate,
        duration=cli_args.duration,
        lead_num=12,
        workers=cli_args.workers,
        batch_size=batch_size,
        distributed=False,
        rank=0,
        local_rank=0,
        world_size=1,
        horovod=False,
        wfep=cli_args.wfep,
        variable_ecg_length=cli_args.variable_ecg_length,
        force_ecg_size=int(cli_args.sampling_rate * cli_args.duration),
    )


def _contrastive_loss(model_out: Dict[str, torch.Tensor]) -> torch.Tensor:
    ecg_features = model_out["ecg_features"]
    text_features = model_out["text_features"]
    logit_scale = model_out["logit_scale"]
    logits_per_ecg = logit_scale * ecg_features @ text_features.t()
    logits_per_text = logits_per_ecg.t()
    labels = torch.arange(ecg_features.shape[0], device=ecg_features.device)
    return 0.5 * (F.cross_entropy(logits_per_ecg, labels) + F.cross_entropy(logits_per_text, labels))


def _run_single(cli_args, model_name: str) -> RunResult:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    effective_precision = cli_args.precision if use_cuda else "fp32"

    model, preprocess_train, preprocess_val = create_model_and_transforms(
        model_name,
        pretrained="",
        precision=effective_precision,
        device=device,
        force_ecg_size=int(cli_args.sampling_rate * cli_args.duration),
        output_dict=True,
    )
    tokenizer = get_tokenizer(model_name)

    data_args = _build_data_args(cli_args, cli_args.batch_size)
    data = get_data(data_args, (preprocess_train, preprocess_val), tokenizer=tokenizer)

    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=cli_args.lr, weight_decay=cli_args.wd)
    autocast = get_autocast(effective_precision)
    input_dtype = get_input_dtype(effective_precision)

    start_time = time.time()
    last_loss = 0.0
    peak_train_mem = 0.0

    for epoch in range(cli_args.epochs):
        data["train"].set_epoch(epoch)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        for step, batch in enumerate(data["train"].dataloader):
            ecgs, texts = batch
            ecgs = ecgs.to(device=device, dtype=input_dtype, non_blocking=True)
            texts = texts.to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                model_out = model(ecgs, texts)
                loss = _contrastive_loss(model_out)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())

            if cli_args.max_train_steps_per_epoch > 0 and (step + 1) >= cli_args.max_train_steps_per_epoch:
                break

        if use_cuda:
            peak_train_mem = max(
                peak_train_mem,
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            )

    model.eval()
    all_ecg_features = []
    all_text_features = []
    last_logit_scale = None

    peak_eval_mem = 0.0
    with torch.no_grad():
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        for step, batch in enumerate(data["test_mimic"].dataloader):
            ecgs, texts = batch
            ecgs = ecgs.to(device=device, dtype=input_dtype, non_blocking=True)
            texts = texts.to(device=device, non_blocking=True)
            with autocast():
                model_out = model(ecgs, texts)
            all_ecg_features.append(model_out["ecg_features"].cpu())
            all_text_features.append(model_out["text_features"].cpu())
            last_logit_scale = model_out["logit_scale"].detach().float().cpu()

            if cli_args.max_eval_steps > 0 and (step + 1) >= cli_args.max_eval_steps:
                break

        if use_cuda:
            peak_eval_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    metrics = get_clip_metrics(
        ecg_features=torch.cat(all_ecg_features),
        text_features=torch.cat(all_text_features),
        logit_scale=last_logit_scale,
        set_name="test_mimic_",
    )

    elapsed = time.time() - start_time

    return RunResult(
        model_name=model_name,
        epochs=cli_args.epochs,
        train_loss=last_loss,
        test_mimic_metrics=metrics,
        peak_train_mem_mb=peak_train_mem if use_cuda else None,
        peak_eval_mem_mb=peak_eval_mem if use_cuda else None,
        elapsed_sec=elapsed,
    )


def _summarize(a: RunResult, b: RunResult) -> Dict[str, object]:
    # a is baseline, b is candidate
    k1 = "test_mimic_ecg_to_text_R@1"
    k5 = "test_mimic_ecg_to_text_R@5"
    k10 = "test_mimic_ecg_to_text_R@10"

    summary = {
        "baseline": a.__dict__,
        "candidate": b.__dict__,
        "delta": {
            "ecg_to_text_R@1": b.test_mimic_metrics.get(k1, 0.0) - a.test_mimic_metrics.get(k1, 0.0),
            "ecg_to_text_R@5": b.test_mimic_metrics.get(k5, 0.0) - a.test_mimic_metrics.get(k5, 0.0),
            "ecg_to_text_R@10": b.test_mimic_metrics.get(k10, 0.0) - a.test_mimic_metrics.get(k10, 0.0),
            "peak_train_mem_mb": None
            if (a.peak_train_mem_mb is None or b.peak_train_mem_mb is None)
            else b.peak_train_mem_mb - a.peak_train_mem_mb,
            "peak_eval_mem_mb": None
            if (a.peak_eval_mem_mb is None or b.peak_eval_mem_mb is None)
            else b.peak_eval_mem_mb - a.peak_eval_mem_mb,
            "elapsed_sec": b.elapsed_sec - a.elapsed_sec,
        },
    }
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage-1 contrastive benchmark on MIMIC: 1d-ViT baseline vs Mamba-hybrid encoder"
    )
    parser.add_argument("--mimic-iv-ecg-path", type=str, required=True)
    parser.add_argument("--ptbxl-path", type=str, default=None)
    parser.add_argument("--champan-path", type=str, default=None)
    parser.add_argument("--sph-path", type=str, default=None)
    parser.add_argument("--wfep", action="store_true", default=False)
    parser.add_argument("--sampling-rate", type=int, default=500)
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--variable-ecg-length", action="store_true", default=False)

    parser.add_argument("--baseline-model", type=str, default="coca_1dvit_baseline")
    parser.add_argument("--candidate-model", type=str, default="coca_ViT-B-32")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--precision", type=str, default="amp", choices=["amp", "fp32", "bf16", "fp16"]) 

    parser.add_argument("--max-train-steps-per-epoch", type=int, default=0,
                        help="0 means full epoch; >0 means truncate each epoch for quick benchmark")
    parser.add_argument("--max-eval-steps", type=int, default=0,
                        help="0 means full test_mimic; >0 means truncated eval")
    parser.add_argument("--output", type=str, default="./logs/stage1_benchmark_results.json")

    return parser.parse_args()


def main():
    args = parse_args()

    baseline = _run_single(args, args.baseline_model)
    candidate = _run_single(args, args.candidate_model)
    summary = _summarize(baseline, candidate)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved benchmark summary to: {output_path}")


if __name__ == "__main__":
    main()
