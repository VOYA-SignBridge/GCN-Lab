"""Prepare the labeled ViSignLanguage-Video competition train folder for xyz experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import pickletools
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import SHAPE
from .multivsl import CANVAS, DEFAULT_VOYA, _extract_video, _sha256, _write_json


DEFAULT_SOURCE = Path(__file__).resolve().parents[2] / "dataset" / "ViSignLanguage-Video" / "dataset" / "dataset"
DEFAULT_OUTPUT = DEFAULT_SOURCE.parents[1] / "processed_xyz_16x9"
DEFAULT_HAND_MODEL = DEFAULT_VOYA / "processed/realtime/assets/hand_landmarker.task"
EXTRACTOR_VERSION = 1
PICKLE_SAFE_OPS = {"PROTO", "FRAME", "EMPTY_DICT", "MEMOIZE", "MARK",
                   "SHORT_BINUNICODE", "BININT1", "BININT2", "BININT",
                   "SETITEMS", "SETITEM", "STOP"}


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def _labels(source: Path) -> dict[str, int]:
    blob = (source / "label_mapping.pkl").read_bytes()
    opcodes = {op.name for op, _, _ in pickletools.genops(blob)}
    if not opcodes <= PICKLE_SAFE_OPS:
        raise ValueError(f"Unsafe or unexpected label mapping opcodes: {opcodes - PICKLE_SAFE_OPS}")
    raw = pickle.loads(blob)
    if not isinstance(raw, dict) or any(not isinstance(k, str) or not isinstance(v, int)
                                        for k, v in raw.items()):
        raise ValueError("Unexpected label mapping format")
    labels = {_nfc(k): v for k, v in raw.items()}
    if len(labels) != len(raw) or set(labels.values()) != set(range(len(labels))):
        raise ValueError("Label mapping has duplicate names or non-contiguous IDs")
    return labels


def catalog(source: Path) -> tuple[list[dict], dict]:
    source = source.resolve()
    train = source / "train"
    if not train.is_dir():
        raise FileNotFoundError(train)
    labels = _labels(source)
    by_hash: dict[str, list[Path]] = defaultdict(list)
    raw_counts: Counter[str] = Counter()
    for path in sorted(train.glob("*/*.mp4")):
        label = _nfc(path.parent.name)
        if label not in labels:
            raise ValueError(f"Unmapped train label: {path.parent.name}")
        by_hash[_sha256(path)].append(path)
        raw_counts[label] += 1
    if set(raw_counts) != set(labels):
        raise ValueError("Some mapped classes have no local training videos")
    rows, conflicts = [], []
    for content_sha, paths in sorted(by_hash.items()):
        names = {_nfc(path.parent.name) for path in paths}
        if len(names) != 1:
            conflicts.append({"content_sha256": content_sha,
                              "labels": sorted(names),
                              "paths": [str(path.relative_to(source)).replace("\\", "/") for path in paths]})
            continue
        path = min(paths, key=lambda item: str(item))
        label = next(iter(names))
        rows.append({"content_sha256": content_sha, "class_id": labels[label],
                     "label_original": label,
                     "video_name": str(path.relative_to(source)).replace("\\", "/"),
                     "duplicate_files": len(paths), "signer_id": "unknown"})
    unique_counts = Counter(row["label_original"] for row in rows)
    return rows, {"source": str(source), "raw_train_videos": sum(raw_counts.values()),
                  "raw_classes": len(raw_counts), "raw_counts_by_class": dict(sorted(raw_counts.items())),
                  "unique_content_groups": len(by_hash), "conflicting_content_groups": conflicts,
                  "usable_unique_videos": len(rows), "usable_classes": len(unique_counts),
                  "unique_counts_by_class": dict(sorted(unique_counts.items())),
                  "label_mapping": dict(sorted(labels.items()))}


def audit(source: Path = DEFAULT_SOURCE) -> dict:
    source = source.resolve()
    rows, report = catalog(source)
    planned = {split: 0 for split in ("train", "val", "test")}
    for count in report["unique_counts_by_class"].values():
        holdout = max(1, round(count * 0.1))
        planned["val"] += holdout
        planned["test"] += holdout
        planned["train"] += count - 2 * holdout
    report["planned_split_before_keypoint_qc"] = planned
    train_hashes = {row["content_sha256"] for row in rows}
    train_hashes.update(item["content_sha256"] for item in report["conflicting_content_groups"])
    test_hashes = {}
    test_counts = {}
    for split in ("public_test", "private_test"):
        files = list((source / split).glob("*.mp4"))
        test_counts[split] = len(files)
        test_hashes[split] = {_sha256(path) for path in files}
    report["unlabeled_test_videos"] = test_counts
    report["content_overlap"] = {
        "train_public_test": len(train_hashes & test_hashes["public_test"]),
        "train_private_test": len(train_hashes & test_hashes["private_test"]),
        "public_private_test": len(test_hashes["public_test"] & test_hashes["private_test"]),
    }
    metadata = source.parents[1] / "dataset_metadata.csv"
    if metadata.is_file():
        with metadata.open(encoding="utf-8-sig", newline="") as handle:
            metadata_rows = list(csv.DictReader(handle))
        labels = report["label_mapping"]
        bad_labels = Counter(_nfc(row["label"]) for row in metadata_rows
                             if _nfc(row["label"]) not in labels)
        report["metadata_csv"] = {"rows": len(metadata_rows),
                                  "rows_with_unmapped_label": sum(bad_labels.values()),
                                  "unmapped_labels": dict(sorted(bad_labels.items()))}
    return report


def extract(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT,
            hand_model: Path = DEFAULT_HAND_MODEL,
            *, min_detected: int = 36, max_videos: int = 0) -> dict:
    if not 1 <= min_detected <= SHAPE[0] or max_videos < 0:
        raise ValueError("Invalid extraction limits")
    source, output, hand_model = source.resolve(), output.resolve(), hand_model.resolve()
    if not hand_model.is_file():
        raise FileNotFoundError(hand_model)
    if output == source or source.is_relative_to(output):
        raise ValueError("Output must not contain the source videos")
    rows, catalog_report = catalog(source)
    if not rows:
        raise ValueError("No non-conflicting labeled videos")
    selected = rows[:max_videos] if max_videos else rows
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features"
    features.mkdir(exist_ok=True)
    extraction_path = output / "extraction.json"
    previous = json.loads(extraction_path.read_text(encoding="utf-8")) if extraction_path.is_file() else {}
    cached = {item["content_sha256"]: item for item in previous.get("accepted", [])}
    model_sha = _sha256(hand_model)

    import cv2
    import mediapipe as mp

    voya = DEFAULT_VOYA.resolve()
    if str(voya) not in sys.path:
        sys.path.insert(0, str(voya))
    from processed.shared.normalization import normalize_hands_vector_126

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    accepted, rejected = [], []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for number, row in enumerate(selected, 1):
            video = (source / row["video_name"]).resolve()
            if not video.is_relative_to(source):
                raise ValueError("Video path escapes source directory")
            signature = hashlib.sha256(json.dumps([
                row["content_sha256"], model_sha, EXTRACTOR_VERSION, CANVAS, min_detected,
            ]).encode()).hexdigest()
            feature = features / f"{row['content_sha256']}.npz"
            old = cached.get(row["content_sha256"])
            if (old and old.get("source_signature") == signature and feature.is_file()
                    and _sha256(feature) == old.get("feature_sha256")):
                accepted.append(old)
                continue
            try:
                sequence, detected, total = _extract_video(
                    video, detector, mp, cv2, normalize_hands_vector_126,
                    deduplicate_frame_indices=True)
                if detected < min_detected:
                    rejected.append({**row, "detected_frames": detected,
                                     "reason": f"fewer than {min_detected}/60 detected frames"})
                    continue
                if sequence.shape != SHAPE or not np.isfinite(sequence).all():
                    raise ValueError("Invalid xyz sequence")
                temporary = features / f"{row['content_sha256']}.tmp.npz"
                np.savez_compressed(temporary, sequence=sequence)
                os.replace(temporary, feature)
                accepted.append({**row, "source_frames": total, "detected_frames": detected,
                                 "source_signature": signature,
                                 "feature_path": str(feature.relative_to(output)).replace("\\", "/"),
                                 "feature_sha256": _sha256(feature)})
            except (OSError, ValueError) as exc:
                rejected.append({**row, "reason": str(exc)})
            if number % 25 == 0:
                print(f"ViSign extraction {number}/{len(selected)}: accepted {len(accepted)}, "
                      f"rejected {len(rejected)}", flush=True)
                _write_json(extraction_path, {"accepted": accepted, "rejected": rejected,
                                              "complete": False})
    counts = Counter(row["class_id"] for row in accepted)
    manifest = {"schema_version": 1, "source": "ViSignLanguage-Video train",
                "source_root": str(source), "extractor_version": EXTRACTOR_VERSION,
                "canvas": list(CANVAS), "aspect_ratio": "16:9",
                "detection_frame": "native", "coordinate_transform": "16:9 letterbox",
                "hand_model_sha256": model_sha, "normalization_version": "hands126_v1",
                "sequence_shape": list(SHAPE), "min_detected_frames": min_detected,
                "candidate_videos": len(selected), "total_unique_train_videos": len(rows),
                "accepted_videos": len(accepted), "accepted_classes": len(counts),
                "counts_by_class_id": dict(sorted(counts.items())),
                "excluded_conflicting_content_groups": len(catalog_report["conflicting_content_groups"]),
                "complete": len(selected) == len(rows), "accepted": accepted, "rejected": rejected}
    _write_json(extraction_path, manifest)
    return manifest


def make_splits(output: Path = DEFAULT_OUTPUT, *, seed: int = 42) -> dict:
    output = output.resolve()
    extraction_path = output / "extraction.json"
    extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
    if not extraction.get("complete") or extraction.get("source") != "ViSignLanguage-Video train":
        raise ValueError("Complete ViSign extraction before creating splits")
    by_class: dict[int, list[dict]] = defaultdict(list)
    for row in extraction["accepted"]:
        by_class[row["class_id"]].append(row)
    groups = {split: [] for split in ("train", "val", "test")}
    excluded = {}
    for class_id, rows in sorted(by_class.items()):
        if len(rows) < 3:
            excluded[str(class_id)] = len(rows)
            continue
        ordered = sorted(rows, key=lambda row: row["content_sha256"])
        random.Random(seed + class_id).shuffle(ordered)
        holdout = max(1, round(len(ordered) * 0.1))
        groups["val"].extend(ordered[:holdout])
        groups["test"].extend(ordered[holdout:2 * holdout])
        groups["train"].extend(ordered[2 * holdout:])
    class_ids = sorted({row["class_id"] for row in groups["train"]})
    if len(class_ids) < 2:
        raise ValueError("Fewer than two classes have three usable clips after extraction")
    original_names = {row["class_id"]: row["label_original"] for row in extraction["accepted"]}
    labels = [{"index": index, "class_uid": f"visign:{class_id}",
               "label_original": original_names[class_id], "class_id": class_id}
              for index, class_id in enumerate(class_ids)]
    split_sha = {split: hashlib.sha256(json.dumps(sorted(row["video_name"] for row in rows)).encode()).hexdigest()
                 for split, rows in groups.items()}
    digest = _sha256(extraction_path)
    manifest = {"schema_version": 1, "source": "ViSignLanguage-Video train",
                "source_extraction_sha256": digest, "normalization_version": "hands126_v1",
                "sequence_shape": list(SHAPE), "split_mode": "sample", "split_seed": seed,
                "split_group": "video_content_sha256", "labels": labels, "splits": groups,
                "split_sha256": split_sha, "source_split_sha256": {"extraction": digest},
                "repo_commit": None, "classes_without_val": [], "classes_without_test": [],
                "classes_excluded_for_low_coverage": excluded,
                "signer_disjoint": False}
    _write_json(output / "manifest.json", manifest)
    return manifest
