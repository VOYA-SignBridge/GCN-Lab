"""Extract frontal Multi-VSL videos as VOYA-compatible 60 x 126 xyz clips."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import FeatureProjection, SHAPE


DEFAULT_VIDEOS = Path(__file__).resolve().parents[2] / "dataset" / "Multi VSL" / "Videos_demo"
DEFAULT_OUTPUT = DEFAULT_VIDEOS.parent / "processed_xyz_16x9"
DEFAULT_VOYA = Path(__file__).resolve().parents[3] / "VOYA-Collector"
VIDEO_NAME = re.compile(r"^.+_center_.+_(signer\d+)_center_ord\d+_(\d+)\.mp4$", re.I)
EXTRACTOR_VERSION = 2
CANVAS = (1280, 720)


def _write_json(path: Path, value: dict | list) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(videos: Path) -> list[dict]:
    videos = videos.resolve()
    if not videos.is_dir():
        raise FileNotFoundError(videos)
    rows = []
    for path in sorted(videos.glob("*.mp4")):
        match = VIDEO_NAME.fullmatch(path.name)
        if match:
            rows.append({"video": path, "signer_id": match.group(1).lower(),
                         "class_id": int(match.group(2))})
    return rows


def audit(videos: Path, *, check_decode: bool = True) -> dict:
    rows = inventory(videos)
    counts = Counter(row["class_id"] for row in rows)
    result = {"videos": len(rows), "classes": len(counts),
              "signers": len({row["signer_id"] for row in rows}),
              "samples_per_class": dict(sorted(counts.items())),
              "class_count_distribution": dict(sorted(Counter(counts.values()).items()))}
    if check_decode:
        import cv2

        readable, unreadable = 0, []
        for row in rows:
            cap = cv2.VideoCapture(str(row["video"]))
            ok, _ = cap.read()
            cap.release()
            if ok:
                readable += 1
            else:
                unreadable.append(row["video"].name)
        result.update({"readable_first_frame": readable, "unreadable_videos": unreadable})
    return result


def _letterbox_transform(width: int, height: int) -> tuple[float, float, float]:
    """Map native normalized landmarks to a 16:9 canvas without cropping."""
    target_width, target_height = CANVAS
    scale = min(target_width / width, target_height / height)
    new_width = min(target_width, max(1, round(width * scale)))
    new_height = min(target_height, max(1, round(height * scale)))
    x = (target_width - new_width) // 2
    y = (target_height - new_height) // 2
    return new_width / target_width, new_height / target_height, x / target_width, y / target_height


def _extract_video(path: Path, detector, mp, cv2, normalize,
                   *, deduplicate_frame_indices: bool = False) -> tuple[np.ndarray, int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise ValueError("No frames")
        selected = np.rint(np.linspace(0, total - 1, SHAPE[0])).astype(int)
        sequence = np.zeros(SHAPE, dtype=np.float32)
        found = 0
        cached_frames: dict[int, tuple[np.ndarray, bool]] = {}
        for position, frame_index in enumerate(selected):
            if deduplicate_frame_indices and int(frame_index) in cached_frames:
                cached_frame, cached_detected = cached_frames[int(frame_index)]
                sequence[position] = cached_frame
                found += cached_detected
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame_index}")
            height, width = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            x_scale, y_scale, x_offset, y_offset = _letterbox_transform(width, height)
            frame = np.zeros(126, dtype=np.float32)
            slots: dict[str, tuple[float, np.ndarray]] = {}
            for index, hand in enumerate(result.hand_landmarks):
                if len(hand) != 21 or index >= len(result.handedness) or not result.handedness[index]:
                    continue
                handedness = result.handedness[index][0]
                # Match VOYA realtime: raw camera-perspective Left maps to user Right.
                side = {"Left": "right", "Right": "left"}.get(handedness.category_name)
                if side is None:
                    continue
                points = np.asarray([[point.x, point.y, point.z] for point in hand], dtype=np.float32)
                points[:, 0] = x_offset + points[:, 0] * x_scale
                points[:, 1] = y_offset + points[:, 1] * y_scale
                points[:, 2] *= x_scale
                if np.isfinite(points).all() and (side not in slots or handedness.score > slots[side][0]):
                    slots[side] = (handedness.score, points)
            if slots:
                found += 1
            for side, (_, points) in slots.items():
                offset = 0 if side == "left" else 63
                frame[offset:offset + 63] = points.reshape(63)
            sequence[position] = normalize(frame)
            if deduplicate_frame_indices:
                cached_frames[int(frame_index)] = (sequence[position].copy(), bool(slots))
        return sequence, found, total
    finally:
        cap.release()


def extract(videos: Path = DEFAULT_VIDEOS, output: Path = DEFAULT_OUTPUT,
            hand_model: Path = DEFAULT_VOYA / "processed/realtime/assets/hand_landmarker.task",
            *, min_detected: int = 36, max_videos: int = 0) -> dict:
    if not 1 <= min_detected <= SHAPE[0] or max_videos < 0:
        raise ValueError("Invalid extraction limits")
    videos, output, hand_model = videos.resolve(), output.resolve(), hand_model.resolve()
    if not hand_model.is_file():
        raise FileNotFoundError(hand_model)
    if output == videos or videos.is_relative_to(output):
        raise ValueError("Output must not contain the source videos")
    all_rows = inventory(videos)
    if not all_rows:
        raise ValueError("No frontal videos found")
    rows = all_rows[:max_videos] if max_videos else all_rows
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features"
    features.mkdir(exist_ok=True)
    extraction_path = output / "extraction.json"
    previous = json.loads(extraction_path.read_text(encoding="utf-8")) if extraction_path.is_file() else {}
    old = {item["video_name"]: item for item in previous.get("accepted", [])}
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
        for number, row in enumerate(rows, 1):
            video = row["video"]
            stat = video.stat()
            signature = hashlib.sha256(json.dumps([
                str(video), stat.st_size, stat.st_mtime_ns, model_sha,
                EXTRACTOR_VERSION, CANVAS, min_detected,
            ]).encode()).hexdigest()
            feature = features / (video.stem + ".npz")
            cached = old.get(video.name)
            if (cached and cached.get("source_signature") == signature and feature.is_file()
                    and _sha256(feature) == cached.get("feature_sha256")):
                accepted.append(cached)
                continue
            try:
                sequence, detected, total = _extract_video(
                    video, detector, mp, cv2, normalize_hands_vector_126)
                if detected < min_detected:
                    rejected.append({"video_name": video.name, "class_id": row["class_id"],
                                     "signer_id": row["signer_id"], "detected_frames": detected,
                                     "reason": f"fewer than {min_detected}/60 detected frames"})
                    continue
                if sequence.shape != SHAPE or not np.isfinite(sequence).all():
                    raise ValueError("Invalid xyz sequence")
                temporary = features / (video.stem + ".tmp.npz")
                np.savez_compressed(temporary, sequence=sequence)
                os.replace(temporary, feature)
                accepted.append({"video_name": video.name, "class_id": row["class_id"],
                                 "signer_id": row["signer_id"], "source_frames": total,
                                 "detected_frames": detected, "source_signature": signature,
                                 "feature_path": str(feature.relative_to(output)).replace("\\", "/"),
                                 "feature_sha256": _sha256(feature)})
            except (OSError, ValueError) as exc:
                rejected.append({"video_name": video.name, "class_id": row["class_id"],
                                 "signer_id": row["signer_id"], "reason": str(exc)})
            if number % 10 == 0:
                print(f"Multi-VSL extraction {number}/{len(rows)}: accepted {len(accepted)}, "
                      f"rejected {len(rejected)}", flush=True)
                _write_json(extraction_path, {"accepted": accepted, "rejected": rejected,
                                              "complete": False})
    counts = Counter(item["class_id"] for item in accepted)
    manifest = {"schema_version": 1, "source": "Multi-VSL frontal video",
                "source_root": str(videos), "extractor_version": EXTRACTOR_VERSION,
                "canvas": list(CANVAS), "aspect_ratio": "16:9",
                "detection_frame": "native", "coordinate_transform": "16:9 letterbox",
                "hand_model": str(hand_model), "hand_model_sha256": model_sha,
                "normalization_version": "hands126_v1", "sequence_shape": list(SHAPE),
                "min_detected_frames": min_detected, "candidate_videos": len(rows),
                "total_frontal_videos": len(all_rows), "accepted_videos": len(accepted),
                "accepted_classes": len(counts), "counts_by_class": dict(sorted(counts.items())),
                "complete": len(rows) == len(all_rows), "accepted": accepted, "rejected": rejected}
    _write_json(extraction_path, manifest)
    return manifest


def make_splits(output: Path, *, seed: int = 42, mode: str = "signer-disjoint") -> dict:
    if mode not in {"signer-disjoint", "sample"}:
        raise ValueError("split mode must be signer-disjoint or sample")
    output = output.resolve()
    source = output / "extraction.json"
    extraction = json.loads(source.read_text(encoding="utf-8"))
    if not extraction.get("complete"):
        raise ValueError("Extraction is incomplete; run all frontal videos before splitting")
    rows = extraction["accepted"]
    if mode == "signer-disjoint":
        signers = sorted({row["signer_id"] for row in rows})
        random.Random(seed).shuffle(signers)
        train_end = round(len(signers) * 0.7)
        val_end = train_end + round(len(signers) * 0.15)
        owners = {signer: split for split, names in (
            ("train", signers[:train_end]), ("val", signers[train_end:val_end]),
            ("test", signers[val_end:])) for signer in names}
        groups = {split: [row for row in rows if owners[row["signer_id"]] == split]
                  for split in ("train", "val", "test")}
    else:
        by_class = defaultdict(list)
        for row in rows:
            by_class[row["class_id"]].append(row)
        groups = {split: [] for split in ("train", "val", "test")}
        rng = random.Random(seed)
        for class_rows in by_class.values():
            rng.shuffle(class_rows)
            if len(class_rows) < 3:
                continue
            groups["val"].append(class_rows[0])
            groups["test"].append(class_rows[1])
            groups["train"].extend(class_rows[2:])
    class_ids = sorted(set.intersection(*(set(row["class_id"] for row in group)
                                          for group in groups.values())))
    if len(class_ids) < 2:
        raise ValueError(f"Only {len(class_ids)} classes cover all train/val/test splits; "
                         "the demo videos are too sparse for a meaningful experiment")
    groups = {split: [row for row in group if row["class_id"] in class_ids]
              for split, group in groups.items()}
    labels = [{"index": index, "class_uid": f"multivsl:{class_id}",
               "label_original": str(class_id), "class_id": class_id}
              for index, class_id in enumerate(class_ids)]
    split_sha = {split: hashlib.sha256(json.dumps(sorted(row["video_name"] for row in group)).encode()).hexdigest()
                 for split, group in groups.items()}
    manifest = {"schema_version": 1, "source": "Multi-VSL frontal video",
                "source_extraction_sha256": _sha256(source), "normalization_version": "hands126_v1",
                "sequence_shape": list(SHAPE), "split_mode": mode, "split_seed": seed,
                "labels": labels, "splits": groups, "split_sha256": split_sha,
                "source_split_sha256": {"extraction": _sha256(source)},
                "repo_commit": None, "classes_without_val": [], "classes_without_test": []}
    _write_json(output / "manifest.json", manifest)
    return manifest


class MultiVSLDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], labels: list[dict], augment=None):
        self.root, self.rows, self.augment = root, rows, augment
        self.targets = {item["class_id"]: item["index"] for item in labels}
        self.label_names = {item["class_id"]: item["label_original"] for item in labels}
        self.class_uids = {item["class_id"]: item["class_uid"] for item in labels}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        item = self.rows[index]
        path = (self.root / item["feature_path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Feature path escapes prepared directory")
        with np.load(path, allow_pickle=False) as archive:
            sequence = np.asarray(archive["sequence"], dtype=np.float32)
        if sequence.shape != SHAPE or not np.isfinite(sequence).all():
            raise ValueError(f"Invalid xyz sequence: {path}")
        if self.augment is not None:
            sequence = np.asarray(self.augment(sequence.copy()), dtype=np.float32)
        meta = {"sample_id": item["video_name"], "label_original": self.label_names[item["class_id"]],
                "class_uid": self.class_uids[item["class_id"]], "signer_id": item["signer_id"],
                "file_path": str(path)}
        return (torch.from_numpy(np.ascontiguousarray(sequence)),
                torch.tensor(self.targets[item["class_id"]], dtype=torch.long), meta)


def load_multivsl(directory: Path, feature_mode: str, augmentation_profile: str,
                  voya_root: Path) -> tuple[dict[str, Dataset], dict]:
    directory = directory.resolve()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    extraction_path = directory / "extraction.json"
    if (manifest.get("source") not in {"Multi-VSL frontal video", "ViSignLanguage-Video train"} or
            manifest.get("sequence_shape") != list(SHAPE) or
            _sha256(extraction_path) != manifest.get("source_extraction_sha256")):
        raise ValueError("Multi-VSL extraction or split manifest changed")
    seen = set()
    signer_sets = {}
    for split, rows in manifest["splits"].items():
        names = {row["video_name"] for row in rows}
        if len(names) != len(rows) or names & seen:
            raise ValueError("Video leakage between splits")
        seen.update(names)
        signer_sets[split] = {row["signer_id"] for row in rows}
        digest = hashlib.sha256(json.dumps(sorted(names)).encode()).hexdigest()
        if digest != manifest["split_sha256"][split]:
            raise ValueError(f"{split} split changed")
        for row in rows:
            path = (directory / row["feature_path"]).resolve()
            if not path.is_relative_to(directory) or _sha256(path) != row["feature_sha256"]:
                raise ValueError(f"Feature changed: {path}")
    if manifest["split_mode"] == "signer-disjoint" and any(
        signer_sets[a] & signer_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("Signer leakage between splits")
    voya_root = voya_root.resolve()
    if str(voya_root) not in sys.path:
        sys.path.insert(0, str(voya_root))
    from processed.train_utils.augmentation import build_train_augment

    augment = build_train_augment(augmentation_profile)
    datasets = {split: FeatureProjection(MultiVSLDataset(
        directory, manifest["splits"][split], manifest["labels"],
        augment if split == "train" else None), feature_mode)
        for split in ("train", "val", "test")}
    return datasets, manifest
