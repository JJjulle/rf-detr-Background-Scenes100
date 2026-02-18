"""
Summarize evaluation results saved by eval_100scenes_masked.

Usage:
  python -m rfdetr.summarize_eval_results --input_dir eval_results [--out summary.json]

It will look for files like <input_dir>/**/metrics_*.json and compute mean/std over
the 12 COCO metrics keys, saving a summary JSON and printing a quick report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


COCO_STAT_KEYS = [
    "AP",           # IoU=0.50:0.95 area=all maxDets=100
    "AP50",         # IoU=0.50
    "AP75",         # IoU=0.75
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",          # maxDets=1
    "AR10",         # maxDets=10
    "AR100",        # maxDets=100
    "AR_small",
    "AR_medium",
    "AR_large",
]


def _stats_to_dict(stats_arr: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for i, k in enumerate(COCO_STAT_KEYS):
        try:
            out[k] = float(stats_arr[i])
        except Exception:
            out[k] = float("nan")
    return out


def find_metric_files(root: Path) -> List[Path]:
    # Look for metrics_*.json in any subdir
    files = list(root.rglob("metrics_*.json"))
    # Also allow metrics at root level
    files += list(root.glob("metrics_*.json"))
    # Dedup while preserving order
    seen = set()
    uniq = []
    for p in files:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def load_metrics(p: Path) -> Dict[str, float] | None:
    try:
        data = json.loads(p.read_text())
    except Exception:
        return None
    m = data.get("metrics")
    if not isinstance(m, dict):
        return None
    return {k: float(m.get(k, float("nan"))) for k in COCO_STAT_KEYS}


def main():
    ap = argparse.ArgumentParser("Summarize eval results (mean/std across videos)")
    ap.add_argument("--input_dir", type=str, required=True, help="Folder with per-video metrics_* JSON files")
    ap.add_argument("--out", type=str, default=None, help="Output summary.json path (defaults to <input_dir>/summary.json)")
    ap.add_argument("--print", dest="do_print", action="store_true", help="Print table to console")
    args = ap.parse_args()

    root = Path(args.input_dir)
    files = find_metric_files(root)
    if not files:
        print(f"No metrics_*.json files found under {root}")
        return

    per_video = {}
    rows = []
    vids = []
    for f in sorted(files):
        met = load_metrics(f)
        if met is None:
            continue
        # Try to infer video id from JSON or filename/parent
        try:
            js = json.loads(f.read_text())
            vid = js.get("video_id")
        except Exception:
            vid = None
        if not vid:
            # fallback: parent dir name or stem suffix
            vid = f.parent.name if f.parent.name.isdigit() else f.stem.split("_")[-1]
        per_video[str(vid)] = met
        vids.append(str(vid))
        rows.append([met.get(k, float("nan")) for k in COCO_STAT_KEYS])

    if not rows:
        print("No valid metrics loaded.")
        return

    M = np.array(rows, dtype=float)
    mean_stats = np.nanmean(M, axis=0)
    std_stats = np.nanstd(M, axis=0, ddof=0)

    out_path = Path(args.out) if args.out else (root / "summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "videos": vids,
        "mean": _stats_to_dict(mean_stats),
        "std": _stats_to_dict(std_stats),
        "per_video": per_video,
    }
    out_path.write_text(json.dumps(summary, indent=2))

    if args.do_print:
        print("\n===== Aggregate across videos =====")
        for k in COCO_STAT_KEYS:
            mv = summary["mean"][k]
            sv = summary["std"][k]
            try:
                print(f"{k:>9}: mean={mv:.4f}  std={sv:.4f}")
            except Exception:
                print(f"{k:>9}: mean={mv}  std={sv}")


if __name__ == "__main__":
    main()
