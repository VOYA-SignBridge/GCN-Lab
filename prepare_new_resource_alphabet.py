"""Freeze a signer-disjoint alphabet split from Lab/new_resource CSV exports.

Only approved, non-flagged samples with local (60, 126) features are used.
Content-identical sequences are counted once. No Drive download is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


LAB_ROOT = Path(__file__).resolve().parent.parent
RESOURCE_ROOT = LAB_ROOT / "new_resource"
VOYA_DATASET = LAB_ROOT.parent / "VOYA-Collector" / "dataset"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "manifests" / "new_resource_alphabet_signer_v1"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=RESOURCE_ROOT / "labels.csv")
    parser.add_argument("--samples", type=Path, default=RESOURCE_ROOT / "samples.csv")
    parser.add_argument("--dataset-root", type=Path, default=VOYA_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-signer", default="S002")
    parser.add_argument("--test-signer", default="S004")
    args = parser.parse_args()

    if args.val_signer == args.test_signer:
        parser.error("Validation and test signers must differ")
    labels = {row["class_uid"]: row for row in read_rows(args.labels)}
    source = read_rows(args.samples)
    split_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    excluded: Counter[str] = Counter()
    seen_content: dict[str, tuple[str, str]] = {}
    feature_sha256: dict[str, str] = {}
    root = args.dataset_root.resolve()

    for row in sorted(source, key=lambda r: r["sample_uid"]):
        label = labels.get(row["class_uid"])
        if label is None:
            raise ValueError(f"Unknown class_uid: {row['class_uid']}")
        if label.get("recognition_profile") != "alphabet":
            continue
        if row.get("review_status") != "approved":
            excluded["not_approved"] += 1
            continue
        if row.get("quality_status") == "flagged":
            excluded["flagged"] += 1
            continue
        signer = row.get("signer_id", "").strip()
        if not signer:
            excluded["missing_signer"] += 1
            continue
        key = Path(row["storage_key"].replace("\\", "/"))
        path = (root / key).resolve()
        if root not in path.parents or not path.is_file():
            excluded["missing_file"] += 1
            continue
        with np.load(path, allow_pickle=False) as archive:
            sequence = archive["sequence"]
        if sequence.shape != (60, 126) or not np.isfinite(sequence).all():
            excluded["invalid_sequence"] += 1
            continue
        digest = hashlib.sha256(np.ascontiguousarray(sequence).tobytes()).hexdigest()
        old = seen_content.get(digest)
        if old:
            if old != (row["class_uid"], signer):
                raise ValueError(f"Identical features have different class/signer: {row['sample_uid']}")
            excluded["duplicate_sequence"] += 1
            continue
        seen_content[digest] = (row["class_uid"], signer)
        feature_sha256[row["storage_key"].replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
        enriched = dict(row)
        for column in ("vocabulary_scope", "recognition_profile", "vocabulary_group", "motion_type", "folder_name"):
            enriched[column] = label.get(column, "")
        enriched["label_slug"] = label["slug"]
        enriched["label_original"] = label["label_original"]
        enriched["file"] = key.name
        split = "val" if signer == args.val_signer else "test" if signer == args.test_signer else "train"
        split_rows[split].append(enriched)

    label_ids = {uid for uid, label in labels.items() if label.get("recognition_profile") == "alphabet"}
    for split in ("train", "val", "test"):
        if not split_rows[split]:
            raise ValueError(f"Empty {split} split")
    if {row["class_uid"] for row in split_rows["train"]} != label_ids:
        raise ValueError("Train split does not contain every alphabet class")
    if {row["class_uid"] for row in split_rows["test"]} != label_ids:
        raise ValueError("Test split does not contain every alphabet class")
    signer_sets = {split: {row["signer_id"] for row in split_rows[split]} for split in ("train", "val", "test")}
    if any(signer_sets[a] & signer_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Signer leakage across splits")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys([*source[0], "vocabulary_scope", "recognition_profile", "vocabulary_group", "motion_type", "folder_name", "label_slug", "file"]))
    for split in ("train", "val", "test"):
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows[split])
    source_hashes = {"labels_csv": sha256(args.labels), "samples_csv": sha256(args.samples)}
    checksum = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    summary = {
        "source": "Lab/new_resource CSV export", "source_sha256": source_hashes,
        "dataset_manifest_checksum": checksum, "split_mode": "signer-disjoint",
        "val_signer": args.val_signer, "test_signer": args.test_signer,
        "rows": {split: len(split_rows[split]) for split in ("train", "val", "test")},
        "signers": {split: sorted(signer_sets[split]) for split in ("train", "val", "test")},
        "classes": {split: len({row["class_uid"] for row in split_rows[split]}) for split in ("train", "val", "test")},
        "excluded": dict(excluded),
    }
    (output / "split_metadata.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    from labcore.data import _signer_tools

    identity, signer_map_sha = _signer_tools(LAB_ROOT.parent / "VOYA-Collector")
    canonical_signers = {split: {identity(row) for row in split_rows[split]} for split in ("train", "val", "test")}
    if any(canonical_signers[a] & canonical_signers[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Canonical signer leakage across splits")
    alphabet_labels = sorted(
        (label for label in labels.values() if label.get("recognition_profile") == "alphabet"),
        key=lambda label: (label["language"], label["recognition_profile"], label["slug"]),
    )
    label_table = [
        {"class_uid": label["class_uid"], "label_original": label["label_original"],
         "language": label["language"], "dialect": label["dialect"], "index": index}
        for index, label in enumerate(alphabet_labels)
    ]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=LAB_ROOT.parent / "VOYA-Collector",
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    lab_manifest = {
        "schema_version": 1, "source": "VOYA new_resource approved alphabet; signer-disjoint",
        "repo_root_at_prepare": str(LAB_ROOT.parent / "VOYA-Collector"),
        "repo_commit": commit, "scope": "alphabet", "split_mode": "signer-disjoint",
        "split_seed": 42, "feature_version": "v1", "source_split_sha256": source_hashes,
        "split_sha256": {split: sha256(output / f"{split}.csv") for split in ("train", "val", "test")},
        "feature_sha256": dict(sorted(feature_sha256.items())),
        "selected_rows": {"alphabet": sum(labels[row["class_uid"]].get("recognition_profile") == "alphabet" for row in source)},
        "usable_rows": {split: len(split_rows[split]) for split in ("train", "val", "test")},
        "rejected_rows": sum(excluded.values()), "rejected_by_label": {},
        "classes_without_train": [],
        "classes_without_val": [label["label_original"] for label in alphabet_labels
                                if label["class_uid"] not in {row["class_uid"] for row in split_rows["val"]}],
        "classes_without_test": [], "labels": label_table,
        "signer_map_sha256": signer_map_sha,
        "signers_per_split": {split: len(canonical_signers[split]) for split in ("train", "val", "test")},
        "signer_fingerprints": {
            split: sorted(hashlib.sha256(signer.encode()).hexdigest()[:16] for signer in canonical_signers[split])
            for split in ("train", "val", "test")
        },
        "dataset_manifest_checksum": checksum,
    }
    (output / "manifest.json").write_text(json.dumps(lab_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
