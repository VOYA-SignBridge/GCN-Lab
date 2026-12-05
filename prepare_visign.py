"""Audit and prepare the labeled ViSignLanguage-Video train folder for Lab xyz models.

Examples:
  python prepare_visign.py audit
  python prepare_visign.py extract --max-videos 10
  python prepare_visign.py extract
  python prepare_visign.py split --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from labcore.multivsl import _write_json
from labcore.visign import (DEFAULT_HAND_MODEL, DEFAULT_OUTPUT, DEFAULT_SOURCE,
                            audit, extract, make_splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="Report labels, duplicate video content, and test overlap")
    extracting = sub.add_parser("extract", help="Extract unique labeled train clips to VOYA xyz format")
    extracting.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    extracting.add_argument("--min-detected-frames", type=int, default=36)
    extracting.add_argument("--max-videos", type=int, default=0,
                            help="0 extracts all; positive values are for smoke runs")
    splitting = sub.add_parser("split", help="Stratify accepted clips by class and content hash")
    splitting.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            report = audit(args.source)
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / "audit.json"
            _write_json(path, report)
            result = {key: report[key] for key in (
                "raw_train_videos", "raw_classes", "unique_content_groups",
                "usable_unique_videos", "usable_classes", "unlabeled_test_videos",
                "content_overlap", "planned_split_before_keypoint_qc")}
            result["conflicting_content_groups"] = len(report["conflicting_content_groups"])
            result["audit"] = str(path)
        elif args.command == "extract":
            report = extract(args.source, args.output, args.hand_model,
                             min_detected=args.min_detected_frames, max_videos=args.max_videos)
            result = {key: report[key] for key in (
                "candidate_videos", "total_unique_train_videos", "accepted_videos",
                "accepted_classes", "complete")}
            result["extraction"] = str(args.output / "extraction.json")
        else:
            manifest = make_splits(args.output, seed=args.seed)
            result = {"manifest": str(args.output / "manifest.json"),
                      "classes": len(manifest["labels"]),
                      "samples_per_split": {split: len(rows) for split, rows in manifest["splits"].items()},
                      "classes_excluded_for_low_coverage": manifest["classes_excluded_for_low_coverage"]}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
