"""Audit and prepare frontal Multi-VSL MP4 videos for Lab xyz experiments.

Examples:
  python prepare_multivsl.py audit
  python prepare_multivsl.py extract --max-videos 3
  python prepare_multivsl.py extract
  python prepare_multivsl.py split --mode signer-disjoint
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from labcore.multivsl import DEFAULT_OUTPUT, DEFAULT_VIDEOS, DEFAULT_VOYA, _write_json, audit, extract, make_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="Count frontal videos/classes and test video decoding")
    extracting = sub.add_parser("extract", help="Write 60-frame xyz clips on a 16:9 letterbox canvas")
    extracting.add_argument("--hand-model", type=Path, default=DEFAULT_VOYA / "processed/realtime/assets/hand_landmarker.task")
    extracting.add_argument("--min-detected-frames", type=int, default=36)
    extracting.add_argument("--max-videos", type=int, default=0, help="0 extracts all; positive values are for smoke runs")
    splitting = sub.add_parser("split", help="Create a train/val/test manifest after full extraction")
    splitting.add_argument("--mode", choices=("signer-disjoint", "sample"), default="signer-disjoint")
    splitting.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            result = audit(args.videos)
            args.output.mkdir(parents=True, exist_ok=True)
            report = args.output / "inventory.json"
            _write_json(report, result)
            per_class = result.pop("samples_per_class")
            result["example_class_61_samples"] = per_class.get(61, 0)
            result["inventory"] = str(report)
        elif args.command == "extract":
            result = extract(args.videos, args.output, args.hand_model,
                             min_detected=args.min_detected_frames, max_videos=args.max_videos)
            result = {key: result[key] for key in (
                "candidate_videos", "total_frontal_videos", "accepted_videos", "accepted_classes", "complete")}
            result["extraction"] = str(args.output / "extraction.json")
        else:
            manifest = make_splits(args.output, seed=args.seed, mode=args.mode)
            result = {"manifest": str(args.output / "manifest.json"), "classes": len(manifest["labels"]),
                      "samples_per_split": {split: len(rows) for split, rows in manifest["splits"].items()},
                      "split_mode": manifest["split_mode"]}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
