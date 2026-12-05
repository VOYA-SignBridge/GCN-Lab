"""Prepare an auditable VOYA split and reuse VOYA's NPZ loader."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


SPLITS = ("train", "val", "test")
SHAPE = (60, 126)
SPLIT_MODES = ("frozen", "signer-disjoint")
LOAD_SPLIT_MODES = (*SPLIT_MODES, "sample")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _feature_path(repo: Path, row: dict[str, str]) -> Path:
    key = (row.get("storage_key") or "").replace("\\", "/").strip()
    if not key.startswith("features/"):
        raise ValueError(f"Missing or unexpected storage_key: {key!r}")
    data_root = (repo / "dataset").resolve()
    path = (data_root / key).resolve()
    if not path.is_relative_to(data_root):
        raise ValueError(f"Feature path leaves dataset root: {key!r}")
    return path


def _valid_feature(path: Path) -> tuple[bool, str]:
    if not path.is_file() or path.stat().st_size == 0:
        return False, "missing_or_empty"
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "sequence" not in archive:
                return False, "no_sequence"
            sequence = archive["sequence"]
            if sequence.shape != SHAPE:
                return False, f"shape_{tuple(sequence.shape)}"
            if not np.issubdtype(sequence.dtype, np.number):
                return False, "non_numeric"
            if not np.isfinite(sequence).all():
                return False, "non_finite"
    except Exception as exc:
        return False, f"unreadable_{type(exc).__name__}"
    return True, ""


def _signer_tools(repo: Path):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from processed.train_utils.signer_identity import LEGACY_SIGNER_MAP_PATH, canonical_signer

    if not LEGACY_SIGNER_MAP_PATH.is_file():
        raise FileNotFoundError(f"VOYA signer alias map is missing: {LEGACY_SIGNER_MAP_PATH}")

    def identity(row: dict[str, str]) -> str:
        return unicodedata.normalize("NFC", canonical_signer(row).strip()).casefold()

    return identity, _sha256(LEGACY_SIGNER_MAP_PATH)


def _assign_signer_disjoint(
    repo: Path,
    valid: dict[str, list[dict[str, str]]],
    feature_sha: dict[str, str],
    seed: int,
) -> tuple[dict[str, list[dict[str, str]]], dict]:
    """Pool frozen rows, remove exact duplicates, then assign whole signers."""
    identity, signer_map_sha = _signer_tools(repo)
    unique: list[dict[str, str]] = []
    seen: dict[tuple[str, str], int] = {}
    duplicate_rows = 0
    for source_split in SPLITS:
        for row in valid[source_split]:
            signer = identity(row)
            if not signer:
                raise ValueError(f"Cannot make a signer-disjoint split: missing signer for {row.get('sample_uid')}")
            key = (row.get("storage_key") or "").replace("\\", "/")
            markers = [("storage_key", key), ("feature_sha256", feature_sha[key])]
            if row.get("sample_uid"):
                markers.append(("sample_uid", row["sample_uid"].strip()))
            matches = {seen[marker] for marker in markers if marker in seen}
            if len(matches) > 1:
                raise ValueError("Conflicting duplicate identities across VOYA source splits")
            if matches:
                old = unique[next(iter(matches))]
                if old["class_uid"] != row["class_uid"] or identity(old) != signer:
                    raise ValueError("A duplicate feature has conflicting class or signer metadata")
                old_key = (old.get("storage_key") or "").replace("\\", "/")
                if feature_sha[old_key] != feature_sha[key]:
                    raise ValueError("A repeated sample UID has conflicting feature content")
                duplicate_rows += 1
                index = next(iter(matches))
            else:
                index = len(unique)
                unique.append(row)
            for marker in markers:
                seen[marker] = index

    by_signer: dict[str, list[dict[str, str]]] = {}
    for row in unique:
        by_signer.setdefault(identity(row), []).append(row)
    if len(by_signer) < 3:
        raise ValueError("Signer-disjoint train/val/test needs at least three identified signers")
    all_classes = {row["class_uid"] for row in unique}
    class_signers = {
        label: {identity(row) for row in unique if row["class_uid"] == label}
        for label in all_classes
    }
    mandatory_train = {next(iter(signers)) for signers in class_signers.values() if len(signers) == 1}
    free = sorted(set(by_signer) - mandatory_train)
    signer_classes = {signer: {row["class_uid"] for row in rows} for signer, rows in by_signer.items()}
    rng = random.Random(seed)

    if len(free) <= 11:
        candidates = itertools.product(SPLITS, repeat=len(free))
    else:
        # Keep the mode usable as more signers arrive; always try each held-out pair.
        pair_candidates = (
            tuple("val" if signer == val else "test" if signer == test else "train" for signer in free)
            for val, test in itertools.permutations(free, 2)
        )
        random_candidates = (
            tuple(rng.choices(SPLITS, weights=(7, 1.5, 1.5), k=len(free)))
            for _ in range(50_000)
        )
        candidates = itertools.chain(pair_candidates, random_candidates)

    best: tuple | None = None
    best_assignment: dict[str, str] | None = None
    total = len(unique)
    for choices in candidates:
        assignment = {signer: "train" for signer in mandatory_train}
        assignment.update(zip(free, choices, strict=True))
        groups = {split: [signer for signer, dest in assignment.items() if dest == split] for split in SPLITS}
        if any(not signers for signers in groups.values()):
            continue
        train_classes = set().union(*(signer_classes[s] for s in groups["train"]))
        if train_classes != all_classes:
            continue
        val_classes = set().union(*(signer_classes[s] for s in groups["val"]))
        test_classes = set().union(*(signer_classes[s] for s in groups["test"]))
        counts = {split: sum(len(by_signer[s]) for s in signers) for split, signers in groups.items()}
        if counts["val"] < 10 or counts["test"] < 10:
            continue
        tie = int.from_bytes(hashlib.sha256(f"{seed}|{sorted(assignment.items())}".encode()).digest()[:8], "big")
        score = (
            len(test_classes), len(val_classes), len(groups["train"]), counts["train"],
            -abs(counts["test"] - round(total * 0.15)),
            -abs(counts["val"] - round(total * 0.15)), tie,
        )
        if best is None or score > best:
            best = score
            best_assignment = assignment
    if best_assignment is None:
        raise ValueError("No signer-disjoint split can retain all classes in train and at least 10 val/test rows")

    assigned = {split: [] for split in SPLITS}
    for row in unique:
        assigned[best_assignment[identity(row)]].append(row)
    for split in SPLITS:
        assigned[split].sort(key=lambda row: (row["class_uid"], row.get("sample_uid") or "", row["storage_key"]))
    meta = {
        "signer_map_sha256": signer_map_sha,
        "duplicate_source_rows_removed": duplicate_rows,
        "signers_per_split": {split: sum(dest == split for dest in best_assignment.values()) for split in SPLITS},
        "signer_fingerprints": {
            split: sorted(hashlib.sha256(s.encode()).hexdigest()[:16]
                          for s, dest in best_assignment.items() if dest == split)
            for split in SPLITS
        },
    }
    return assigned, meta


def prepare_voya(
    repo: Path, output: Path, scope: str, *, split_mode: str = "frozen", split_seed: int = 42,
) -> dict:
    """Write filtered CSVs; never alter the frozen source split or feature files."""
    repo = repo.resolve()
    output = output.resolve()
    if scope not in {"all", "alphabet"}:
        raise ValueError("scope must be all or alphabet")
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {SPLIT_MODES}")
    existing_manifest = output / "manifest.json"
    if existing_manifest.is_file():
        existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if existing.get("split_mode", "frozen") != split_mode or existing.get("scope") != scope:
            raise ValueError(f"Output already contains a different manifest: {existing_manifest}")
    source = repo / "processed" / "splits"
    if not all((source / f"{name}.csv").is_file() for name in SPLITS):
        raise FileNotFoundError(f"VOYA split CSVs missing from {source}")
    frozen_path = source / "FROZEN_RESEARCH_SPLITS.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    source_sha = {split: _sha256(source / f"{split}.csv") for split in SPLITS}
    for split in SPLITS:
        if source_sha[split] != frozen["files"][f"{split}.csv"]["sha256"]:
            raise ValueError(f"Frozen VOYA {split}.csv does not match its recorded SHA-256")
    output.mkdir(parents=True, exist_ok=True)

    fieldnames: dict[str, list[str]] = {}
    selected: dict[str, list[dict[str, str]]] = {}
    valid: dict[str, list[dict[str, str]]] = {}
    rejected: list[dict[str, str]] = []
    class_details: dict[str, dict[str, str]] = {}
    checked: dict[Path, tuple[bool, str]] = {}
    feature_sha: dict[str, str] = {}

    for split in SPLITS:
        csv_path = source / f"{split}.csv"
        columns, rows = _rows(csv_path)
        fieldnames[split] = columns
        chosen = [
            row for row in rows
            if scope == "all" or re.fullmatch(r"[A-Z]", (row.get("label_original") or "").strip())
        ]
        selected[split] = chosen
        good: list[dict[str, str]] = []
        for row in chosen:
            uid = (row.get("class_uid") or "").strip()
            if not uid:
                raise ValueError(f"{split} row lacks class_uid: {row.get('sample_uid')}")
            detail = {
                "class_uid": uid,
                "label_original": (row.get("label_original") or "").strip(),
                "language": (row.get("language") or "").strip(),
                "dialect": (row.get("dialect") or "").strip(),
            }
            old = class_details.setdefault(uid, detail)
            if old != detail:
                raise ValueError(f"Conflicting metadata for class_uid={uid}")
            path = _feature_path(repo, row)
            if path not in checked:
                checked[path] = _valid_feature(path)
            ok, reason = checked[path]
            if ok:
                good.append(row)
                feature_sha[(row.get("storage_key") or "").replace("\\", "/")] = _sha256(path)
            else:
                rejected.append({
                    "split": split,
                    "sample_uid": row.get("sample_uid") or "",
                    "class_uid": uid,
                    "label_original": detail["label_original"],
                    "storage_key": row.get("storage_key") or "",
                    "reason": reason,
                })
        valid[split] = good

    split_meta = {}
    if split_mode == "signer-disjoint":
        valid, split_meta = _assign_signer_disjoint(repo, valid, feature_sha, split_seed)
        used_keys = {(row.get("storage_key") or "").replace("\\", "/")
                     for rows in valid.values() for row in rows}
        feature_sha = {key: feature_sha[key] for key in used_keys}

    train_uids = {row["class_uid"] for row in valid["train"]}
    excluded = sorted(set(class_details) - train_uids)
    if not train_uids:
        raise ValueError("No VOYA classes have a readable training sample")
    # A class without train samples cannot be predicted by a supervised model.
    output_columns = list(dict.fromkeys(column for split in SPLITS for column in fieldnames[split]))
    for split in SPLITS:
        valid[split] = [row for row in valid[split] if row["class_uid"] in train_uids]

    labels = sorted((class_details[uid] for uid in train_uids), key=lambda x: (
        x["language"], x["dialect"], x["label_original"], x["class_uid"]
    ))
    for index, detail in enumerate(labels):
        detail["index"] = index
    mapping = {detail["class_uid"]: detail["index"] for detail in labels}
    for split in SPLITS:
        for row in valid[split]:
            if row["class_uid"] not in mapping:
                raise AssertionError("Unexpected class after filtering")
        path = output / f"{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=output_columns if split_mode == "signer-disjoint" else fieldnames[split])
            writer.writeheader()
            writer.writerows(valid[split])

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        commit = "unknown"
    manifest = {
        "schema_version": 1,
        "source": "VOYA frozen research pool regrouped by signer" if split_mode == "signer-disjoint" else "VOYA frozen research split",
        "repo_root_at_prepare": str(repo),
        "repo_commit": commit,
        "scope": scope,
        "split_mode": split_mode,
        "split_seed": split_seed if split_mode == "signer-disjoint" else None,
        "feature_version": "v1",
        "source_split_sha256": source_sha,
        "split_sha256": {split: _sha256(output / f"{split}.csv") for split in SPLITS},
        "feature_sha256": dict(sorted(feature_sha.items())),
        "selected_rows": {split: len(selected[split]) for split in SPLITS},
        "usable_rows": {split: len(valid[split]) for split in SPLITS},
        "rejected_rows": len(rejected),
        "rejected_by_label": dict(sorted(Counter(item["label_original"] for item in rejected).items())),
        "classes_without_train": [class_details[uid] for uid in excluded],
        "classes_without_val": [item["label_original"] for item in labels
                                if item["class_uid"] not in {row["class_uid"] for row in valid["val"]}],
        "classes_without_test": [item["label_original"] for item in labels
                                 if item["class_uid"] not in {row["class_uid"] for row in valid["test"]}],
        "labels": labels,
        **split_meta,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "rejected.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


class FeatureProjection(Dataset):
    """Use the same VOYA samples as 42x2 or 42x3 hand landmarks."""

    def __init__(self, source: Dataset, feature_mode: str):
        if feature_mode not in {"xy", "xyz"}:
            raise ValueError("feature_mode must be xy or xyz")
        self.source = source
        self.feature_mode = feature_mode

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int):
        x, y, meta = self.source[index]
        if tuple(x.shape) != SHAPE:
            raise ValueError(f"Expected VOYA {SHAPE}, got {tuple(x.shape)}")
        if self.feature_mode == "xy":
            x = x.reshape(60, 42, 3)[..., :2].contiguous().reshape(60, 84)
        return x, y, meta


def _verify_split_integrity(repo: Path, manifest_dir: Path, manifest: dict) -> None:
    identity, signer_map_sha = _signer_tools(repo)
    if manifest.get("signer_map_sha256") != signer_map_sha:
        raise ValueError("VOYA signer alias map changed since prepare; rerun prepare")
    hashes = manifest["feature_sha256"]
    seen: dict[str, set] = {kind: set() for kind in ("signer", "sample_uid", "storage_key", "feature_sha256")}
    for split in SPLITS:
        _, rows = _rows(manifest_dir / f"{split}.csv")
        values = {kind: set() for kind in seen}
        for row in rows:
            signer = identity(row)
            if not signer:
                raise ValueError(f"Missing signer in {split}: {row.get('sample_uid')}")
            key = (row.get("storage_key") or "").replace("\\", "/")
            values["signer"].add(signer)
            values["sample_uid"].add((row.get("sample_uid") or "").strip())
            values["storage_key"].add(key)
            values["feature_sha256"].add(hashes[key])
        values["sample_uid"].discard("")
        for kind, current in values.items():
            if kind == "signer" and manifest["split_mode"] == "sample":
                continue
            if current & seen[kind]:
                raise ValueError(f"Prepared manifest has shared {kind} across splits")
            seen[kind].update(current)


def load_voya(
    repo: Path, manifest_dir: Path, feature_mode: str, *, augmentation_profile: str = "none",
) -> tuple[dict[str, Dataset], dict]:
    """Load the prepared split using the production VOYA NPZSignDataset."""
    repo = repo.resolve()
    manifest_dir = manifest_dir.resolve()
    manifest = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest version")
    if manifest.get("split_mode", "frozen") not in LOAD_SPLIT_MODES:
        raise ValueError("Unsupported split mode in manifest")
    for split in SPLITS:
        if _sha256(manifest_dir / f"{split}.csv") != manifest["split_sha256"][split]:
            raise ValueError(f"Prepared {split}.csv changed after audit")
    if not manifest.get("feature_sha256"):
        raise ValueError("Feature hashes absent; rerun prepare")
    if manifest.get("split_mode") in ("signer-disjoint", "sample"):
        _verify_split_integrity(repo, manifest_dir, manifest)
    dataset_root = (repo / "dataset").resolve()
    for key, expected in manifest["feature_sha256"].items():
        path = (dataset_root / key).resolve()
        if not path.is_relative_to(dataset_root) or not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Feature changed since audit: {key}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from processed.train_utils.augmentation import build_train_augment
    from processed.train_utils.dataset_loader import NPZSignDataset

    train_augment = build_train_augment(augmentation_profile)
    mapping = {item["class_uid"]: int(item["index"]) for item in manifest["labels"]}
    datasets = {}
    for split in SPLITS:
        source = NPZSignDataset(
            manifest_dir / f"{split}.csv",
            root=repo / "dataset" / "features",
            class_uid_to_target_idx=mapping,
            to_tensor=True,
            feature_version="v1",
            augment_fn=train_augment if split == "train" else None,
        )
        expected = manifest["usable_rows"][split]
        if len(source) != expected:
            raise RuntimeError(f"{split} changed since audit: expected {expected}, loaded {len(source)}")
        datasets[split] = FeatureProjection(source, feature_mode)
    return datasets, manifest
