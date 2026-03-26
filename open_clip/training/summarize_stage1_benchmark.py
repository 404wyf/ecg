import argparse
import json
from pathlib import Path
from typing import Any, Dict


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}"
    return str(v)


def _get_metric(run: Dict[str, Any], key: str) -> Any:
    return run.get("test_mimic_metrics", {}).get(key)


def _table_for_result(title: str, result: Dict[str, Any]) -> str:
    base = result["baseline"]
    cand = result["candidate"]
    delta = result["delta"]

    lines = []
    lines.append(f"## {title}")
    lines.append("")
    lines.append("| Metric | Baseline (1d-ViT) | Candidate (Mamba-Hybrid) | Delta (Cand - Base) |")
    lines.append("|---|---:|---:|---:|")

    for key in [
        "test_mimic_ecg_to_text_R@1",
        "test_mimic_ecg_to_text_R@5",
        "test_mimic_ecg_to_text_R@10",
        "test_mimic_text_to_ecg_R@1",
        "test_mimic_text_to_ecg_R@5",
        "test_mimic_text_to_ecg_R@10",
    ]:
        b = _get_metric(base, key)
        c = _get_metric(cand, key)
        d = None if (b is None or c is None) else (c - b)
        lines.append(f"| {key} | {_fmt(b)} | {_fmt(c)} | {_fmt(d)} |")

    lines.append(f"| peak_train_mem_mb | {_fmt(base.get('peak_train_mem_mb'))} | {_fmt(cand.get('peak_train_mem_mb'))} | {_fmt(delta.get('peak_train_mem_mb'))} |")
    lines.append(f"| peak_eval_mem_mb | {_fmt(base.get('peak_eval_mem_mb'))} | {_fmt(cand.get('peak_eval_mem_mb'))} | {_fmt(delta.get('peak_eval_mem_mb'))} |")
    lines.append(f"| elapsed_sec | {_fmt(base.get('elapsed_sec'))} | {_fmt(cand.get('elapsed_sec'))} | {_fmt(delta.get('elapsed_sec'))} |")
    lines.append("")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize stage1 benchmark JSON outputs into markdown")
    parser.add_argument("--quick", type=str, required=True, help="Quick benchmark JSON file")
    parser.add_argument("--full", type=str, required=True, help="Full benchmark JSON file")
    parser.add_argument("--output", type=str, required=True, help="Output markdown file path")
    return parser.parse_args()


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    quick = _load_json(args.quick)
    full = _load_json(args.full)

    out = []
    out.append("# Stage-1 Retrieval Benchmark Summary")
    out.append("")
    out.append(_table_for_result("Quick Run", quick))
    out.append(_table_for_result("Full Run", full))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out), encoding="utf-8")

    print(f"Saved markdown summary to: {output_path}")


if __name__ == "__main__":
    main()
