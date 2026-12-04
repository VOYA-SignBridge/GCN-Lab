"""Audit signer, session, and exact-sample overlap in a prepared Lab manifest."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

from labcore.data import _signer_tools
from run import DEFAULT_VOYA_ROOT, LAB_ROOT


SPLITS = ("train", "val", "test")


def audit(manifest_dir: Path, voya_root: Path = DEFAULT_VOYA_ROOT) -> dict:
    manifest = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    identity, signer_map_sha = _signer_tools(voya_root.resolve())
    feature_hashes = manifest["feature_sha256"]
    rows = {}
    for split in SPLITS:
        with (manifest_dir / f"{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows[split] = list(csv.DictReader(handle))

    def values(split: str, field: str) -> set:
        result = set()
        for row in rows[split]:
            if field == "signer":
                value = identity(row)
            elif field == "signer_session":
                signer = identity(row)
                session = (row.get("session_id") or "").strip()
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
        "split_mode": manifest.get("split_mode", "frozen"),
        "signer_map_matches_prepare": manifest.get("signer_map_sha256") in (None, signer_map_sha),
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
    parser.add_argument("--voya-root", type=Path, default=DEFAULT_VOYA_ROOT)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest_dir, args.voya_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
