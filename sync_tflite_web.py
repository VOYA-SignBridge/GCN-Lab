"""Copy verified TFLite artifacts into the backend-free Lab/web site.

Only the browser model, label list, and a small public metadata file are copied;
training checkpoints and metrics stay in CTR-GCN/runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path


LAB_ROOT = Path(__file__).resolve().parent
RUNS = LAB_ROOT / "runs"
WEB_MODELS = LAB_ROOT.parent / "web" / "public" / "models"
FILES = ("model.tflite", "labels.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_run(directory: Path) -> tuple[dict, list] | None:
    if not all((directory / file).is_file() for file in (*FILES, "model_info.json")):
        return None
    info = json.loads((directory / "model_info.json").read_text(encoding="utf-8"))
    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    error = info.get("tflite_max_abs_logit_error")
    if (info.get("input_shape") != [1, 60, 126]
            or info.get("normalization_version") != "hands126_v1"
            or not isinstance(error, (int, float)) or not math.isfinite(error) or error > .01
            or info.get("tflite_sha256") != sha256(directory / "model.tflite")
            or not labels
            or sorted(label.get("index") for label in labels) != list(range(len(labels)))):
        return None
    return info, labels


def sync(source: Path, destination: Path) -> dict:
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir() or not destination.parent.is_dir():
        raise FileNotFoundError("Runs or Lab/web/public directory is missing")
    models = []
    for info_path in sorted(source.glob("tflite_*/**/model_info.json"), reverse=True):
        run_dir = info_path.parent
        checked = valid_run(run_dir)
        if checked is None:
            print(f"Skipped incomplete or invalid TFLite export: {run_dir}")
            continue
        info, labels = checked
        relative = run_dir.relative_to(source)
        if any(part in ("..", ".") for part in relative.parts):
            raise ValueError("Unexpected run path")
        target = destination / relative
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copy2(run_dir / name, target / name)
        public_info = {key: info.get(key) for key in (
            "preset", "architecture", "scope", "split_mode", "split_seed",
            "normalization_version", "input_shape", "input_dtype", "output",
            "best_epoch", "test_accuracy", "test_macro_f1_supported",
            "training_device", "tflite_sha256", "tflite_max_abs_logit_error",
        )}
        (target / "model_info.json").write_text(
            json.dumps(public_info, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        folder = relative.as_posix()
        models.append({
            "id": folder, "run_id": relative.parts[0], "title": info["architecture"],
            "scope": info["scope"], "split_mode": info["split_mode"],
            "classes": len(labels), "feature_mode": "xyz",
            "best_epoch": info.get("best_epoch"), "test_accuracy": info.get("test_accuracy"),
            "test_macro_f1_supported": info.get("test_macro_f1_supported"),
            "sha256": info["tflite_sha256"],
            "val_classes_with_support": info.get("classes_with_val_support"),
            "test_classes_with_support": info.get("classes_with_test_support"),
            "model_url": f"/models/{folder}/model.tflite",
            "labels_url": f"/models/{folder}/labels.json",
            "info_url": f"/models/{folder}/model_info.json",
        })
    runs = []
    for run_id in dict.fromkeys(model["run_id"] for model in models):
        first = next(model for model in models if model["run_id"] == run_id)
        runs.append({"id": run_id, "title": run_id.replace("tflite_", ""), "scope": first["scope"]})
    catalog = {"runs": runs, "models": models, "default_run": runs[0]["id"] if runs else None}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"model_versions": len(models), "runs": len(runs),
                      "catalog": str(destination / "catalog.json")}, ensure_ascii=False))
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--destination", type=Path, default=WEB_MODELS)
    args = parser.parse_args()
    sync(args.runs, args.destination)


if __name__ == "__main__":
    main()
