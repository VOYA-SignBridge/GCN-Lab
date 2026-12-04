"""Audit signer, session, and exact-sample overlap in a prepared Lab manifest."""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from itertools import combinations
from pathlib import Path

from run import LAB_ROOT


SPLITS = ("train", "val", "test")


def _identity(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip()).casefold()


def audit(manifest_dir: Path) -> dict:
    manifest = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    feature_hashes = manifest["feature_sha256"]
    rows = {}
    for split in SPLITS:
        with (manifest_dir / f"{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows[split] = list(csv.DictReader(handle))

    def values(split: str, field: str) -> set:
        result = set()
        for row in rows[split]:
            if field == "signer":
                value = _identity(row.get("user_id") or "")
            elif field == "signer_session":
                signer = _identity(row.get("user_id") or "")
                session = _identity(row.get("session_id") or "")
                value = (signer, session) if signer and session else None
            elif field == "feature_sha256":
                key = (row.get("storage_key") or "").replace("\\", "/")
                value = feature_hashes.get(key)
            else:
                value = (row.get(field) or "").strip()
            if value:
                result.add(value)
        return result

    fields = ("signer", "signer_session", "sample_uid", "storage_key", "feature_sha256")
    sets = {split: {field: values(split, field) for field in fields} for split in SPLITS}
    pairs = {}
    for left, right in combinations(SPLITS, 2):
        pairs[f"{left}_{right}"] = {
            f"shared_{field}": len(sets[left][field] & sets[right][field])
            for field in fields
        }
    return {
        "manifest_dir": str(manifest_dir.resolve()),
        "split_counts": {
            split: {
                "rows": len(rows[split]),
                "classes": len({row["class_uid"] for row in rows[split]}),
                "signers": len(sets[split]["signer"]),
            }
            for split in SPLITS
        },
        "pairwise_overlap": pairs,
        "signer_disjoint": all(pair["shared_signer"] == 0 for pair in pairs.values()),
        "exact_sample_disjoint": all(
            pair["shared_sample_uid"] == pair["shared_storage_key"] == pair["shared_feature_sha256"] == 0
            for pair in pairs.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=LAB_ROOT / "manifests" / "voya_alphabet_v1")
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
