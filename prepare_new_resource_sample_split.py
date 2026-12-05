"""Re-split the audited VOYA alphabet pool by sample, as VOYA deployment did.

Each class is shuffled independently with the same seed and split 70/15/15.
The source pool is the already audited new_resource signer-disjoint manifest;
no additional or duplicate feature sequences are admitted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from labcore.data import _signer_tools


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "manifests" / "new_resource_alphabet_signer_v1"
SPLITS = ("train", "val", "test")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = (args.output or ROOT / "manifests" / f"new_resource_alphabet_sample_s{args.seed}_v1").resolve()
    if output == source:
        parser.error("Output must differ from source manifest")

    original = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if original.get("scope") != "alphabet" or original.get("split_mode") != "signer-disjoint":
        raise ValueError("Source must be the audited VOYA alphabet signer-disjoint manifest")
    columns: list[str] | None = None
    pool: list[dict[str, str]] = []
    for split in SPLITS:
        path = source / f"{split}.csv"
        if digest(path) != original["split_sha256"][split]:
            raise ValueError(f"Source {split}.csv changed since audit")
        names, rows = read_csv(path)
        if columns is None:
            columns = names
        elif names != columns:
            raise ValueError("Source CSV columns differ")
        pool.extend(rows)
    if len(pool) != sum(original["usable_rows"].values()):
        raise ValueError("Source pool size differs from manifest")
    ids = [row["sample_uid"] for row in pool]
    keys = [row["storage_key"].replace("\\", "/") for row in pool]
    feature_hashes = original["feature_sha256"]
    if (len(ids) != len(set(ids)) or len(keys) != len(set(keys))
            or set(keys) != set(feature_hashes) or len(set(feature_hashes.values())) != len(pool)):
        raise ValueError("Source pool contains repeated sample, path, or feature content")

    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in pool:
        by_class[row["class_uid"]].append(row)
    if set(by_class) != {item["class_uid"] for item in original["labels"]}:
        raise ValueError("Source pool class coverage differs from manifest")
    assigned: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for class_uid in sorted(by_class):
        items = sorted(by_class[class_uid], key=lambda row: row["sample_uid"])
        random.Random(args.seed).shuffle(items)
        n = len(items)
        if n < 3:
            raise ValueError(f"Class {class_uid} has fewer than three samples")
        n_train = max(1, round(n * 0.70))
        n_val = max(1, round(n * 0.15))
        if n_train + n_val >= n:
            n_train -= 1
        assigned["train"].extend(items[:n_train])
        assigned["val"].extend(items[n_train:n_train + n_val])
        assigned["test"].extend(items[n_train + n_val:])
    expected_classes = set(by_class)
    if any({row["class_uid"] for row in assigned[split]} != expected_classes for split in SPLITS):
        raise ValueError("Class coverage incomplete in a sample split")

    repo = Path(original["repo_root_at_prepare"]).resolve()
    identity, signer_map_sha = _signer_tools(repo)
    if signer_map_sha != original["signer_map_sha256"]:
        raise ValueError("VOYA signer alias map changed since source audit")
    signers = {split: {identity(row) for row in assigned[split]} for split in SPLITS}
    if any(not value or "" in value for value in signers.values()):
        raise ValueError("Unresolved signer in sample split")
    overlaps = {
        "train_val": len(signers["train"] & signers["val"]),
        "train_test": len(signers["train"] & signers["test"]),
        "val_test": len(signers["val"] & signers["test"]),
    }
    if not all(overlaps.values()):
        raise ValueError(f"Expected overlapping signers in all split pairs: {overlaps}")

    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(assigned[split])
    manifest = {
        **original,
        "source": "VOYA new_resource approved alphabet; VOYA-style class-stratified sample split",
        "split_mode": "sample",
        "split_seed": args.seed,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "derived_from_manifest_sha256": digest(source / "manifest.json"),
        "split_sha256": {split: digest(output / f"{split}.csv") for split in SPLITS},
        "usable_rows": {split: len(assigned[split]) for split in SPLITS},
        "classes_without_train": [],
        "classes_without_val": [],
        "classes_without_test": [],
        "signers_per_split": {split: len(signers[split]) for split in SPLITS},
        "signer_overlap_counts": overlaps,
        "signer_fingerprints": {
            split: sorted(hashlib.sha256(signer.encode()).hexdigest()[:16] for signer in signers[split])
            for split in SPLITS
        },
    }
    manifest["dataset_manifest_checksum"] = hashlib.sha256(json.dumps({
        "source_checksum": original["dataset_manifest_checksum"],
        "split_sha256": manifest["split_sha256"],
        "seed": args.seed,
    }, sort_keys=True).encode()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(output / "manifest.json"), "samples": len(pool),
                      "rows": manifest["usable_rows"], "classes": len(expected_classes),
                      "signers_per_split": manifest["signers_per_split"],
                      "signer_overlap_counts": overlaps}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
