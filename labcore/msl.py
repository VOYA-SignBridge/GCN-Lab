"""Convert selected MSL static recordings into VOYA-compatible training clips."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import FeatureProjection, SHAPE


MSL_LABELS = ("B", "C", "I", "L", "O", "U", "V")
GROUPS = ("lsm-abc-A", "lsm-abc-B", "lsm-abc-C")
NAME = re.compile(r"S(\d+)-([A-Z])-(\d+)-(\d+)\.jpg", re.IGNORECASE)
DEFAULT_SOURCE = Path(__file__).resolve().parents[2] / "dataset" / "MSL-ABC"
DEFAULT_OUTPUT = DEFAULT_SOURCE / "processed_voya60"
DEFAULT_HAND_MODEL = Path(__file__).resolve().parents[3] / "VOYA-Collector" / "processed" / "realtime" / "assets" / "hand_landmarker.task"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_root(path: Path) -> Path:
    path = path.resolve()
    for candidate in (path, path / "MSL-ABC"):
        if all((candidate / group / split).is_dir() for group in GROUPS for split in ("train", "test")):
            return candidate
    raise FileNotFoundError(f"MSL-ABC train/test groups missing under {path}")


def _signers(root: Path, split: str) -> set[str]:
    signers = set()
    for group in GROUPS:
        for label in MSL_LABELS:
            for path in (root / group / split / label).glob("*.jpg"):
                match = NAME.fullmatch(path.name)
                if match and match.group(2).upper() == label:
                    signers.add(f"MSL:S{int(match.group(1)):02d}")
    return signers


def _recordings(root: Path, takes_per_signer_group: int, max_per_label: int) -> list[dict]:
    grouped: dict[tuple[str, str, str, int], list[tuple[int, Path]]] = defaultdict(list)
    for group in GROUPS:
        for label in MSL_LABELS:
            directory = root / group / "train" / label
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for path in directory.glob("*.jpg"):
                match = NAME.fullmatch(path.name)
                if not match or match.group(2).upper() != label:
                    raise ValueError(f"Unexpected MSL filename or label: {path}")
                signer = f"MSL:S{int(match.group(1)):02d}"
                grouped[(group, label, signer, int(match.group(3)))].append((int(match.group(4)), path))

    by_signer: dict[tuple[str, str, str], list[tuple[int, list[tuple[int, Path]]]]] = defaultdict(list)
    for (group, label, signer, take), frames in grouped.items():
        frames.sort(key=lambda item: item[0])
        indices = [index for index, _ in frames]
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate frame index: {group}/{label}/{signer}/{take}")
        by_signer[(group, label, signer)].append((take, frames))

    candidates = []
    for (group, label, signer), takes in sorted(by_signer.items()):
        for take, frames in sorted(takes, key=lambda item: (-len(item[1]), item[0]))[:takes_per_signer_group]:
            if len(frames) < 30:
                continue
            selected = frames[(len(frames) - 60) // 2:(len(frames) - 60) // 2 + 60] if len(frames) >= 60 else [
                frames[int(round(index))] for index in np.linspace(0, len(frames) - 1, 60)
            ]
            clip_id = hashlib.sha256(f"{group}/{label}/{signer}/{take}".encode()).hexdigest()[:16]
            candidates.append({"id": clip_id, "group": group, "label": label, "signer": signer,
                               "take": take, "source_frames": len(frames), "selected": selected})
    if max_per_label:
        seen: Counter[str] = Counter()
        limited = []
        # Spread a capped run across signers and variation groups reproducibly.
        for candidate in sorted(candidates, key=lambda item: (item["label"], item["id"])):
            if seen[candidate["label"]] < max_per_label:
                limited.append(candidate)
                seen[candidate["label"]] += 1
        candidates = limited
    return candidates


def _extract_clip(selected: list[tuple[int, Path]], detector, mp, cv2, normalize) -> tuple[np.ndarray, int, str]:
    digest = hashlib.sha256()
    observations = []
    votes: Counter[str] = Counter()
    for _, path in selected:
        raw = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(raw)
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            observations.append(None)
            continue
        best = max(range(len(result.hand_landmarks)), key=lambda index: (
            result.handedness[index][0].score if index < len(result.handedness) and result.handedness[index] else 0.0
        ))
        landmarks = result.hand_landmarks[best]
        if len(landmarks) != 21:
            observations.append(None)
            continue
        raw_label = (result.handedness[best][0].category_name
                     if best < len(result.handedness) and result.handedness[best] else "")
        # VOYA realtime swaps MediaPipe's camera-perspective handedness.
        side = "right" if raw_label == "Left" else "left" if raw_label == "Right" else ""
        if side:
            votes[side] += 1
        observations.append(np.asarray([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32))
    detected = sum(item is not None for item in observations)
    if not votes:
        return np.zeros(SHAPE, dtype=np.float32), detected, digest.hexdigest()
    side = votes.most_common(1)[0][0]
    offset = 63 if side == "right" else 0
    sequence = np.zeros(SHAPE, dtype=np.float32)
    for index, hand in enumerate(observations):
        if hand is None:
            continue
        frame = np.zeros(126, dtype=np.float32)
        frame[offset:offset + 63] = hand.reshape(63)
        sequence[index] = normalize(frame)
    return sequence, detected, digest.hexdigest()


def prepare_msl(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT,
                hand_model: Path = DEFAULT_HAND_MODEL, *, min_detected: int = 48,
                takes_per_signer_group: int = 1, max_per_label: int = 0) -> dict:
    """Build one 60-frame clip per selected MSL recording, using MSL train only."""
    if not 1 <= min_detected <= 60 or takes_per_signer_group < 1 or max_per_label < 0:
        raise ValueError("Invalid MSL preparation limits")
    source = _source_root(source)
    output = output.resolve()
    hand_model = hand_model.resolve()
    if not hand_model.is_file():
        raise FileNotFoundError(f"MediaPipe hand model missing: {hand_model}")
    if output == source or source.is_relative_to(output):
        raise ValueError("MSL output must not replace the source dataset")
    train_signers = _signers(source, "train")
    test_signers = _signers(source, "test")
    if train_signers & test_signers:
        raise ValueError("MSL train/test share signer identities")
    candidates = _recordings(source, takes_per_signer_group, max_per_label)
    if not candidates:
        raise ValueError("No MSL recordings found")
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features"
    features.mkdir(exist_ok=True)
    model_sha = _sha256(hand_model)
    previous_path = output / "manifest.json"
    partial_path = output / "manifest.partial.json"
    cache_path = partial_path if partial_path.is_file() else previous_path
    previous = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    cached = {item["id"]: item for item in previous.get("clips", [])}

    import cv2
    import mediapipe as mp
    from processed.shared.normalization import normalize_hands_vector_126

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    accepted = []
    rejected = []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for number, clip in enumerate(candidates, 1):
            path = features / f"{clip['id']}.npz"
            old = cached.get(clip["id"])
            # A cached clip is safe only while the chosen source frames and model agree.
            selected_names = [str(frame.relative_to(source)) for _, frame in clip["selected"]]
            source_stat = [(name, frame.stat().st_size, frame.stat().st_mtime_ns)
                           for name, (_, frame) in zip(selected_names, clip["selected"], strict=True)]
            signature = hashlib.sha256(json.dumps(source_stat, ensure_ascii=False).encode()).hexdigest()
            if (old and old.get("source_signature") == signature and old.get("hand_model_sha256") == model_sha
                    and old.get("min_detected") == min_detected and path.is_file()
                    and _sha256(path) == old.get("feature_sha256")):
                accepted.append(old)
                continue
            try:
                sequence, detected, source_sha = _extract_clip(
                    clip["selected"], detector, mp, cv2, normalize_hands_vector_126
                )
                if detected < min_detected:
                    rejected.append({"id": clip["id"], "label": clip["label"],
                                     "reason": f"detected {detected}/60 frames"})
                    continue
                if not np.isfinite(sequence).all() or sequence.shape != SHAPE:
                    raise ValueError("Invalid normalized sequence")
                temporary = features / f"{clip['id']}.tmp.npz"
                np.savez_compressed(temporary, sequence=sequence)
                os.replace(temporary, path)
                accepted.append({
                    "id": clip["id"], "label_original": clip["label"], "signer_id": clip["signer"],
                    "variation_group": clip["group"], "take": clip["take"],
                    "source_frames": clip["source_frames"], "selected_frames": selected_names,
                    "detected_frames": detected, "source_sha256": source_sha,
                    "source_signature": signature, "hand_model_sha256": model_sha,
                    "min_detected": min_detected, "feature_path": str(path.relative_to(output)),
                    "feature_sha256": _sha256(path),
                })
            except (OSError, ValueError) as exc:
                rejected.append({"id": clip["id"], "label": clip["label"], "reason": str(exc)})
            if number % 25 == 0:
                temporary_partial = output / "manifest.partial.tmp.json"
                temporary_partial.write_text(json.dumps({"clips": accepted}, ensure_ascii=False) + "\n", encoding="utf-8")
                os.replace(temporary_partial, partial_path)
                print(f"MSL extraction: {number}/{len(candidates)}, accepted {len(accepted)}, rejected {len(rejected)}", flush=True)
    counts = Counter(item["label_original"] for item in accepted)
    (output / "rejected.json").write_text(
        json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    missing = sorted(set(MSL_LABELS) - set(counts))
    if missing:
        raise ValueError(f"No accepted MSL clips for: {missing}; see {output / 'rejected.json'}")
    manifest = {
        "schema_version": 1, "source": "MSL Alphabet static JPG train split",
        "source_root": str(source), "hand_model": str(hand_model),
        "hand_model_sha256": model_sha, "normalization_version": "hands126_v1",
        "sequence_shape": list(SHAPE), "labels": list(MSL_LABELS),
        "min_detected": min_detected, "takes_per_signer_group": takes_per_signer_group,
        "max_per_label": max_per_label, "train_signers": sorted(train_signers),
        "excluded_test_signers": sorted(test_signers), "counts_by_label": dict(sorted(counts.items())),
        "clips": accepted, "rejected": rejected,
        "license": "CC-BY-4.0", "citation": "https://doi.org/10.5281/zenodo.10067509",
    }
    temporary_manifest = output / "manifest.tmp.json"
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, previous_path)
    partial_path.unlink(missing_ok=True)
    return manifest


class MSLTrainDataset(Dataset):
    def __init__(self, manifest_path: Path, voya_labels: list[dict], augmentation_profile: str):
        self.manifest_path = manifest_path.resolve()
        self.root = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1 or self.manifest.get("sequence_shape") != list(SHAPE):
            raise ValueError("Unsupported MSL manifest")
        if set(self.manifest.get("labels", [])) != set(MSL_LABELS):
            raise ValueError("MSL manifest must contain exactly B,C,I,L,O,U,V")
        if set(self.manifest.get("train_signers", [])) & set(self.manifest.get("excluded_test_signers", [])):
            raise ValueError("MSL signer leakage")
        by_label: dict[str, list[dict]] = defaultdict(list)
        for item in voya_labels:
            by_label[item["label_original"]].append(item)
        if any(len(by_label[label]) != 1 for label in MSL_LABELS):
            raise ValueError("VOYA manifest must have exactly one class for each MSL letter")
        self.mapping = {label: by_label[label][0] for label in MSL_LABELS}
        self.clips = self.manifest["clips"]
        if not self.clips or set(item["label_original"] for item in self.clips) != set(MSL_LABELS):
            raise ValueError("MSL manifest lacks a required label")
        if any(item["signer_id"] in self.manifest["excluded_test_signers"] for item in self.clips):
            raise ValueError("MSL test signer included in training clips")
        for item in self.clips:
            path = (self.root / item["feature_path"]).resolve()
            if not path.is_relative_to(self.root) or _sha256(path) != item["feature_sha256"]:
                raise ValueError(f"MSL feature missing or changed: {path}")
        from processed.train_utils.augmentation import build_train_augment
        self.augment = build_train_augment(augmentation_profile)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int):
        item = self.clips[index]
        path = self.root / item["feature_path"]
        with np.load(path, allow_pickle=False) as archive:
            sequence = np.asarray(archive["sequence"], dtype=np.float32)
        if sequence.shape != SHAPE or not np.isfinite(sequence).all():
            raise ValueError(f"Invalid MSL clip: {path}")
        if self.augment is not None:
            sequence = np.asarray(self.augment(sequence.copy()), dtype=np.float32)
        label = self.mapping[item["label_original"]]
        meta = {
            "sample_id": item["id"], "label_slug": item["label_original"].lower(),
            "label_original": item["label_original"], "file_path": str(path),
            "class_uid": label["class_uid"], "signer_id": item["signer_id"],
            "language": label["language"], "dialect": label["dialect"],
        }
        return torch.from_numpy(np.ascontiguousarray(sequence)), torch.tensor(label["index"], dtype=torch.long), meta


def load_msl_train(manifest_path: Path, voya_labels: list[dict], feature_mode: str,
                   augmentation_profile: str) -> Dataset:
    return FeatureProjection(MSLTrainDataset(manifest_path, voya_labels, augmentation_profile), feature_mode)
