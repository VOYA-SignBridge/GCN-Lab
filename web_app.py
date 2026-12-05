"""Local camera preview for VOYA Lab checkpoints.

Run ``python web_app.py`` after comparisons finish, then open
http://127.0.0.1:8765. Pass --run-dir to choose the initially selected run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from labcore.models import MODEL_NAMES, build_model
from run import DEFAULT_VOYA_ROOT, LAB_ROOT, _device


STATIC_ROOT = LAB_ROOT / "web" / "static"
RUNS_ROOT = LAB_ROOT / "runs"
MODEL_TITLES = {
    "voya_handgcn": "VOYA HandGCN",
    "hd_gcn": "HD-GCN",
    "ctr_gcn": "CTR-GCN",
}
VOYA_RUN_ID = "voya-original"
VOYA_MODEL_ID = f"{VOYA_RUN_ID}:bang-chu-cai"


def available_run_dirs(requested: Path | None) -> tuple[list[Path], Path]:
    """List complete suites; comparison.json is written after all three models finish."""
    candidates = sorted(
        RUNS_ROOT.glob("compare_*/comparison.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    suites = []
    for path in candidates:
        suite = path.parent.resolve()
        if not all((suite / name / "best.pt").is_file() for name in MODEL_NAMES):
            continue
        try:
            comparison = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # A comparison still being written is picked up next time.
        if isinstance(comparison, dict) and isinstance(comparison.get("runs"), list) and len(comparison["runs"]) == len(MODEL_NAMES):
            suites.append(suite)
    if requested is not None:
        selected = requested.resolve()
        if selected not in suites:
            path = selected / "comparison.json"
            try:
                comparison = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise FileNotFoundError(f"Comparison is not complete: {path}") from exc
            if not isinstance(comparison, dict) or not isinstance(comparison.get("runs"), list) or len(comparison["runs"]) != len(MODEL_NAMES) or not all(
                (selected / name / "best.pt").is_file() for name in MODEL_NAMES
            ):
                raise FileNotFoundError(f"Comparison has missing checkpoints: {selected}")
        else:
            suites.remove(selected)
        suites.insert(0, selected)
    elif suites:
        selected = suites[0]
    else:
        raise FileNotFoundError("No completed compare_* run found. Finish `python run.py compare ...` first.")
    return suites, selected


def choose_run_dir(requested: Path | None) -> Path:
    return available_run_dirs(requested)[1]


def run_title(suite: Path, comparison: dict) -> str:
    if suite.name.startswith("compare_newresource_alphabet_voyaonly_"):
        augment = comparison.get("augmentation", {}).get("profile", "none")
        split = "signer trộn" if comparison.get("split_mode") == "sample" else "signer riêng"
        return f"Lab · chỉ VOYA new_resource · {split} · xyz · aug {augment}"
    match = re.match(r"compare_(\d{8}T\d{6}Z)_", suite.name)
    if not match:
        return suite.name
    local_time = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(
        tzinfo=timezone.utc
    ).astimezone(timezone(timedelta(hours=7)))
    if comparison.get("scope") == "visign":
        return f"{local_time:%d/%m/%Y %H:%M} · ViSign từ vựng · xyz · aug {comparison.get('augmentation', {}).get('profile', 'none')}"
    if comparison.get("scope") == "multivsl":
        return f"{local_time:%d/%m/%Y %H:%M} · Multi-VSL từ vựng · {comparison.get('feature_mode', '?')}"
    split = {"signer-disjoint": "signer riêng", "sample": "signer trộn"}.get(
        comparison.get("split_mode"), "split cũ")
    augment = comparison.get("augmentation", {}).get("profile", "none")
    external = " · MSL B/C/I/L/O/U/V" if comparison.get("external_train") else ""
    return f"{local_time:%d/%m/%Y %H:%M} · {split} · {comparison.get('feature_mode', '?')} · aug {augment}{external}"


class PredictionRequest(BaseModel):
    model: str
    frames: list[list[float]]


class Predictor:
    def __init__(self, suites: list[Path], default_suite: Path, voya_root: Path,
                 device_name: str, requested_run: Path | None = None):
        self.device = _device(device_name)
        self.lock = Lock()
        self.catalog_lock = Lock()
        self.loaded: dict[str, torch.nn.Module] = {}
        voya_root = voya_root.resolve()
        if str(voya_root) not in sys.path:
            sys.path.insert(0, str(voya_root))
        from processed.shared.normalization import normalize_hands_vector_126

        self.normalize_frame = normalize_hands_vector_126
        self.checkpoints: dict[str, dict] = {}
        self.models: list[dict] = []
        self.runs: list[dict] = []
        self.known_suites: set[Path] = set()
        self.known_voya_experiments: set[Path] = set()
        self.preferred_voya_run_id: str | None = None
        self.requested_run = requested_run.resolve() if requested_run else None
        for suite in suites:
            self._add_suite(suite)
        self._add_voya_alphabet(voya_root)
        self._refresh_voya_experiments()
        self.default_run = self.preferred_voya_run_id or self._run_id(default_suite)

    @staticmethod
    def _run_id(suite: Path) -> str:
        return hashlib.sha256(str(suite).encode("utf-8")).hexdigest()[:16]

    def _add_suite(self, suite: Path) -> None:
        """Validate the entire suite before exposing any checkpoint to the web."""
        run_id = self._run_id(suite)
        comparison = json.loads((suite / "comparison.json").read_text(encoding="utf-8"))
        split_mode = comparison.get("split_mode", "frozen")
        run = {
            "id": run_id,
            "title": run_title(suite, comparison),
            "scope": comparison.get("scope"),
            "split_mode": split_mode,
            "feature_mode": comparison.get("feature_mode"),
            "augmentation_profile": comparison.get("augmentation", {}).get("profile", "none"),
            "run_dir": str(suite),
        }
        expected_labels = None
        expected_split = None
        checkpoints = {}
        models = []
        for name in MODEL_NAMES:
            path = suite / name / "best.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint.get("model") != name:
                raise ValueError(f"Checkpoint model mismatch: {path}")
            labels = checkpoint.get("labels")
            if not isinstance(labels, list) or not labels:
                raise ValueError(f"Checkpoint has no labels: {path}")
            if expected_labels is None:
                expected_labels = labels
                expected_split = checkpoint.get("prepared_split_sha256")
            elif labels != expected_labels or checkpoint.get("prepared_split_sha256") != expected_split:
                raise ValueError(f"Checkpoints in {suite} use different labels or data splits")
            feature_mode = checkpoint.get("feature_mode")
            if feature_mode not in {"xy", "xyz"}:
                raise ValueError(f"Unsupported feature mode in {path}: {feature_mode}")
            metrics_path = suite / name / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
            model_id = f"{run_id}:{name}"
            checkpoints[model_id] = checkpoint
            models.append({
                "id": model_id,
                "run_id": run_id,
                "architecture": name,
                "title": MODEL_TITLES[name],
                "scope": comparison.get("scope"),
                "feature_mode": feature_mode,
                "split_mode": split_mode,
                "augmentation_profile": run["augmentation_profile"],
                "classes": len(labels),
                "best_epoch": checkpoint.get("epoch"),
                "test_accuracy": metrics.get("test", {}).get("accuracy"),
                "test_macro_f1": metrics.get("test", {}).get("macro_f1_supported"),
                "val_classes_with_support": metrics.get("classes_with_val_support"),
                "test_classes_with_support": metrics.get("classes_with_test_support"),
            })
        self.checkpoints.update(checkpoints)
        self.models.extend(models)
        self.runs.append(run)
        self.known_suites.add(suite)

    def _add_voya_alphabet(self, voya_root: Path) -> None:
        """Expose the alphabet checkpoint promoted by VOYA's realtime config."""
        config_root = voya_root / "backend" / "realtime_service" / "config"
        registry = json.loads((config_root / "models.json").read_text(encoding="utf-8"))
        entries = [item for item in registry["models"] if item.get("id") == "bang-chu-cai"]
        if len(entries) != 1:
            raise ValueError("VOYA realtime config must contain one alphabet model")
        entry = entries[0]
        path = (config_root / entry["checkpoint_path"]).resolve()
        if not path.is_relative_to(config_root.resolve()) or not path.is_file():
            raise FileNotFoundError(f"VOYA alphabet checkpoint is missing: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint.get("model_type") != "HandGCN"
                or checkpoint.get("feature_dim") != 126
                or checkpoint.get("seq_len") != 60
                or checkpoint.get("normalization_version") != "hands126_v1"
                or entry.get("normalization_version") != "hands126_v1"):
            raise ValueError(f"Unsupported VOYA alphabet checkpoint contract: {path}")
        label_map = checkpoint.get("idx_to_label")
        count = checkpoint.get("num_classes")
        if not isinstance(label_map, dict) or set(label_map) != set(range(count)):
            raise ValueError(f"VOYA alphabet checkpoint labels are incomplete: {path}")
        labels = [label_map[index] for index in range(count)]
        if any(not isinstance(label, dict) or not label.get("label_original") or not label.get("label_key")
               for label in labels):
            raise ValueError(f"VOYA alphabet checkpoint labels are invalid: {path}")
        from processed.train_utils.models import get_model_class

        model = get_model_class("handgcn").from_config(
            input_dim=126, output_dim=count, config=checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.loaded[VOYA_MODEL_ID] = model.to(self.device).eval()
        self.checkpoints[VOYA_MODEL_ID] = {
            "feature_mode": "xyz", "labels": labels, "source": "voya-original",
            "normalization_version": "hands126_v1",
        }
        self.runs.append({
            "id": VOYA_RUN_ID, "title": "VOYA gốc · Bảng chữ cái",
            "split_mode": "voya-original", "feature_mode": "xyz",
            "augmentation_profile": "full", "run_dir": str(path.parent),
        })
        self.models.append({
            "id": VOYA_MODEL_ID, "run_id": VOYA_RUN_ID,
            "architecture": "voya_original_handgcn", "title": "VOYA HandGCN gốc",
            "feature_mode": "xyz", "split_mode": "voya-original",
            "augmentation_profile": "full", "classes": count,
            "best_epoch": checkpoint.get("epoch"), "test_accuracy": None,
            "test_macro_f1": None, "val_classes_with_support": None,
            "test_classes_with_support": None,
        })

    def _refresh_voya_experiments(self) -> None:
        """Expose completed VOYA trainer checkpoints described by a Lab manifest."""
        for manifest_path in sorted(RUNS_ROOT.glob("voya_original_newresource_*/web_model.json")):
            run_root = manifest_path.parent.resolve()
            if run_root in self.known_voya_experiments:
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                relative = Path(manifest["checkpoint"])
                path = (run_root / relative).resolve()
                if relative.is_absolute() or not path.is_relative_to(run_root) or not path.is_file():
                    raise ValueError("Checkpoint path is missing or outside run directory")
                expected_sha = manifest.get("checkpoint_sha256")
                if expected_sha and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
                    raise ValueError("Checkpoint checksum does not match web manifest")
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if (checkpoint.get("model_type") != "HandGCN"
                        or checkpoint.get("recognition_profile") != "alphabet"
                        or checkpoint.get("feature_dim") != 126
                        or checkpoint.get("seq_len") != 60
                        or checkpoint.get("normalization_version") != "hands126_v1"):
                    raise ValueError("Checkpoint does not match the VOYA alphabet camera contract")
                label_map = checkpoint.get("idx_to_label")
                count = checkpoint.get("num_classes")
                if not isinstance(count, int) or not isinstance(label_map, dict) or set(label_map) != set(range(count)):
                    raise ValueError("Checkpoint label mapping is incomplete")
                labels = [label_map[index] for index in range(count)]
                if any(not isinstance(label, dict) or not label.get("label_original") or not label.get("label_key") for label in labels):
                    raise ValueError("Checkpoint labels are invalid")
                from processed.train_utils.models import get_model_class

                model = get_model_class("handgcn").from_config(
                    input_dim=126, output_dim=count, config=checkpoint["model_config"])
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                run_id = self._run_id(run_root)
                model_id = f"{run_id}:voya_original_handgcn"
                metrics = checkpoint.get("metrics") or {}
                selection = checkpoint.get("model_selection") or {}
                self.loaded[model_id] = model.to(self.device).eval()
                self.checkpoints[model_id] = {
                    "feature_mode": "xyz", "labels": labels, "source": "voya-new-resource",
                    "normalization_version": "hands126_v1",
                }
                self.runs.append({
                    "id": run_id, "title": manifest.get("title", "VOYA HandGCN · new_resource"),
                    "split_mode": manifest.get("split_mode", "signer-disjoint"),
                    "feature_mode": "xyz", "augmentation_profile": manifest.get("augmentation_profile", "full"),
                    "run_dir": str(run_root),
                })
                self.models.append({
                    "id": model_id, "run_id": run_id,
                    "architecture": "voya_original_handgcn", "title": "VOYA HandGCN gốc · new_resource",
                    "feature_mode": "xyz", "split_mode": manifest.get("split_mode", "signer-disjoint"),
                    "augmentation_profile": manifest.get("augmentation_profile", "full"), "classes": count,
                    "best_epoch": selection.get("best_epoch"), "test_accuracy": metrics.get("test_acc"),
                    "test_macro_f1": metrics.get("test_f1"),
                    "val_classes_with_support": manifest.get("val_classes_with_support"),
                    "test_classes_with_support": manifest.get("test_classes_with_support"),
                })
                if manifest.get("default_for_web"):
                    self.preferred_voya_run_id = run_id
                self.known_voya_experiments.add(run_root)
            except Exception as exc:
                print(f"Skipping unreadable VOYA experiment {manifest_path}: {exc}", file=sys.stderr)

    def refresh(self) -> dict:
        """Pick up newly finished comparisons without replacing the active model."""
        with self.catalog_lock:
            suites, selected = available_run_dirs(self.requested_run)
            for suite in suites:
                if suite not in self.known_suites:
                    try:
                        self._add_suite(suite)
                    except Exception as exc:
                        print(f"Skipping unreadable comparison {suite}: {exc}", file=sys.stderr)
            self._refresh_voya_experiments()
            order = {self._run_id(suite): index for index, suite in enumerate(suites)}
            self.runs.sort(key=lambda run: order.get(run["id"], len(order)))
            self.models.sort(key=lambda model: (order.get(model["run_id"], len(order)),
                                                MODEL_NAMES.index(model["architecture"])
                                                if model["architecture"] in MODEL_NAMES else len(MODEL_NAMES)))
            selected_id = self._run_id(selected)
            if self.requested_run is None and self.preferred_voya_run_id:
                selected_id = self.preferred_voya_run_id
            if selected_id in {run["id"] for run in self.runs}:
                self.default_run = selected_id
            return {
                "run_dir": str(selected), "default_run": self.default_run,
                "device": str(self.device), "runs": list(self.runs), "models": list(self.models),
            }

    def predict(self, model_id: str, frames: list[list[float]]) -> dict:
        if model_id not in self.checkpoints:
            raise ValueError(f"Unknown checkpoint: {model_id}")
        if len(frames) != 60 or any(len(frame) != 126 for frame in frames):
            raise ValueError("Expected exactly 60 frames with 126 values each")
        raw = np.asarray(frames, dtype=np.float32)
        if raw.shape != (60, 126) or not np.isfinite(raw).all():
            raise ValueError("Frames must contain finite numeric values")
        if not np.any(raw):
            raise ValueError("No hand landmarks in the sequence")
        checkpoint = self.checkpoints[model_id]
        normalization_version = checkpoint.get("normalization_version", "hands126_v1")
        if normalization_version != "hands126_v1":
            raise ValueError(f"Unsupported normalization version: {normalization_version}")
        normalized = np.stack([self.normalize_frame(frame, normalization_version) for frame in raw])
        feature_mode = checkpoint["feature_mode"]
        if feature_mode == "xy":
            features = normalized.reshape(60, 42, 3)[..., :2].reshape(60, 84).copy()
        else:
            features = normalized
        with self.lock:
            model = self.loaded.get(model_id)
            if model is None:
                labels = checkpoint["labels"]
                base_width = int(checkpoint.get("model_config", {}).get("base_width", 16))
                model = build_model(checkpoint["model"], features.shape[1], len(labels), base_width=base_width)
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                model = model.to(self.device).eval()
                self.loaded[model_id] = model
            with torch.inference_mode():
                tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
                probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        indices = np.argsort(probabilities)[::-1][:3]
        labels = checkpoint["labels"]
        top = [
            {
                "label": labels[int(index)]["label_original"],
                "class_uid": labels[int(index)].get("class_uid", labels[int(index)].get("label_key")),
                "confidence": float(probabilities[index]),
            }
            for index in indices
        ]
        return {"model": model_id, "device": str(self.device), "top": top, **top[0]}


def create_app(*, run_dir: Path | None = None, voya_root: Path = DEFAULT_VOYA_ROOT,
               device: str = "auto") -> FastAPI:
    suites, selected = available_run_dirs(run_dir)
    vendor_root = voya_root / "frontend" / "node_modules" / "@mediapipe" / "hands"
    if not (vendor_root / "hands.js").is_file():
        raise FileNotFoundError(f"MediaPipe browser package missing: {vendor_root}")
    predictor = Predictor(suites, selected, voya_root, device, requested_run=run_dir)
    app = FastAPI(title="VOYA Lab Model Preview")
    app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
    app.mount("/vendor", StaticFiles(directory=vendor_root), name="vendor")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_ROOT / "index.html")

    @app.get("/api/models")
    async def list_models() -> dict:
        return await run_in_threadpool(predictor.refresh)

    @app.post("/api/predict")
    async def predict(request: PredictionRequest) -> dict:
        try:
            return predictor.predict(request.model, request.frames)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="The comparison selected when the page opens")
    parser.add_argument("--voya-root", type=Path, default=DEFAULT_VOYA_ROOT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = create_app(run_dir=args.run_dir, voya_root=args.voya_root, device=args.device)
    print(f"Previewing {app.title} at http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
