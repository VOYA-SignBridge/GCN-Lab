"""Evaluate two VOYA HandGCN checkpoints on the same local alphabet test CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch


LAB_ROOT = Path(__file__).resolve().parent.parent
VOYA_ROOT = LAB_ROOT.parent / "VOYA-Collector"
DEFAULT_SPLIT = Path(__file__).resolve().parent / "manifests" / "new_resource_alphabet_signer_v1" / "test.csv"
DEFAULT_NEW_RUN = Path(__file__).resolve().parent / "runs" / "voya_original_newresource_alphabet_s42"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("model_type") != "HandGCN" or checkpoint.get("feature_dim") != 126
            or checkpoint.get("seq_len") != 60 or checkpoint.get("normalization_version") != "hands126_v1"):
        raise ValueError(f"Unexpected VOYA HandGCN contract: {path}")
    from processed.train_utils.models import get_model_class

    model = get_model_class("handgcn").from_config(
        input_dim=126, output_dim=checkpoint["num_classes"], config=checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    keys = [checkpoint["idx_to_label"][index]["label_key"] for index in range(checkpoint["num_classes"])]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Repeated label keys in {path}")
    return model.to(device).eval(), keys, checkpoint


def score(name: str, checkpoint_path: Path, rows: list[dict[str, str]], dataset_root: Path,
          truth_keys: list[str], device: torch.device, batch_size: int) -> dict:
    model, class_keys, checkpoint = load_checkpoint(checkpoint_path, device)
    if set(class_keys) != set(truth_keys):
        raise ValueError(f"Different label vocabularies in {name}")
    predictions: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            arrays = []
            for row in batch:
                path = (dataset_root / row["storage_key"]).resolve()
                if dataset_root not in path.parents:
                    raise ValueError(f"Feature path escapes dataset root: {row['storage_key']}")
                with np.load(path, allow_pickle=False) as archive:
                    sequence = np.asarray(archive["sequence"], dtype=np.float32)
                if sequence.shape != (60, 126) or not np.isfinite(sequence).all():
                    raise ValueError(f"Invalid feature sequence: {path}")
                arrays.append(sequence)
            tensor = torch.from_numpy(np.stack(arrays)).to(device)
            index = model(tensor).argmax(dim=1).cpu().tolist()
            predictions.extend(class_keys[i] for i in index)
    label_keys = sorted(set(truth_keys))
    confusion = {label: Counter() for label in label_keys}
    for true, predicted in zip(truth_keys, predictions, strict=True):
        confusion[true][predicted] += 1
    per_class = []
    for label in label_keys:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_total = sum(confusion[other][label] for other in label_keys)
        precision = tp / predicted_total if predicted_total else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"label_key": label, "support": support, "precision": precision,
                          "recall": recall, "f1": f1})
    return {
        "name": name, "checkpoint": str(checkpoint_path),
        "checkpoint_split_version": checkpoint.get("split_version"),
        "checkpoint_dataset_manifest_checksum": checkpoint.get("dataset_manifest_checksum"),
        "samples": len(rows), "classes_with_support": sum(item["support"] > 0 for item in per_class),
        "accuracy": sum(true == pred for true, pred in zip(truth_keys, predictions, strict=True)) / len(rows),
        "macro_f1": sum(item["f1"] for item in per_class) / len(per_class),
        "per_class": per_class,
        "confusion_matrix": [[confusion[true][pred] for pred in label_keys] for true in label_keys],
        "label_order": label_keys,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--labels", type=Path, default=LAB_ROOT / "new_resource" / "labels.csv")
    parser.add_argument("--dataset-root", type=Path, default=VOYA_ROOT / "dataset")
    parser.add_argument("--old-checkpoint", type=Path, default=VOYA_ROOT / "backend" / "realtime_service" / "config" / "checkpoints" / "handgcn_alphabet_20260913_153844.pt")
    parser.add_argument("--new-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_NEW_RUN / "old_vs_new_test.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.new_checkpoint is None:
        args.new_checkpoint = next(DEFAULT_NEW_RUN.glob("**/handgcn_alphabet_*.pt"), None)
        if args.new_checkpoint is None:
            parser.error("No new VOYA checkpoint found; pass --new-checkpoint")
    if str(VOYA_ROOT) not in sys.path:
        sys.path.insert(0, str(VOYA_ROOT))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    labels = {row["class_uid"]: row for row in read_rows(args.labels)}
    rows = read_rows(args.test_csv)
    truth = [f"{labels[row['class_uid']]['language']}/{labels[row['class_uid']]['recognition_profile']}/{labels[row['class_uid']]['slug']}" for row in rows]
    if len(rows) != len({row["sample_uid"] for row in rows}):
        raise ValueError("Duplicate test sample UID")
    result = {
        "test_csv": str(args.test_csv), "dataset_root": str(args.dataset_root),
        "evaluation_note": "Old checkpoint training split unavailable locally; overlap with this test cannot be excluded.",
        "models": [
            score("voya_old", args.old_checkpoint, rows, args.dataset_root.resolve(), truth, device, args.batch_size),
            score("voya_new", args.new_checkpoint, rows, args.dataset_root.resolve(), truth, device, args.batch_size),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in result["models"]:
        print(f"{item['name']}: accuracy={item['accuracy']:.4f} macro_f1={item['macro_f1']:.4f} "
              f"n={item['samples']} classes={item['classes_with_support']}")
    print(args.output)


if __name__ == "__main__":
    main()
