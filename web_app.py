"""Local camera preview for VOYA Lab checkpoints.

Run ``python web_app.py`` after a three-model comparison has finished, then
open http://127.0.0.1:8765. Pass --run-dir to select a specific comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from labcore.models import MODEL_NAMES, build_model
from run import DEFAULT_VOYA_ROOT, LAB_ROOT, _device


STATIC_ROOT = LAB_ROOT / "web" / "static"
RUNS_ROOT = LAB_ROOT / "runs"
MODEL_TITLES = {
    "voya_handgcn": "VOYA HandGCN",
    "hd_gcn": "HD-GCN",
    "ctr_gcn": "CTR-GCN",
}


def choose_run_dir(requested: Path | None) -> Path:
    """Use the newest completed, non-verification comparison by default."""
    if requested is not None:
        suite = requested.resolve()
        if not (suite / "comparison.json").is_file():
            raise FileNotFoundError(f"Comparison is not complete: {suite / 'comparison.json'}")
        return suite
    candidates = sorted(
        RUNS_ROOT.glob("compare_*/comparison.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No completed compare_* run found. Finish `python run.py compare ...` first.")
    return candidates[0].parent.resolve()


class PredictionRequest(BaseModel):
    model: str
    frames: list[list[float]]


class Predictor:
    def __init__(self, suite: Path, voya_root: Path, device_name: str):
        self.suite = suite
        self.device = _device(device_name)
        self.lock = Lock()
        self.loaded: dict[str, torch.nn.Module] = {}
        voya_root = voya_root.resolve()
        if str(voya_root) not in sys.path:
            sys.path.insert(0, str(voya_root))
        from processed.shared.normalization import normalize_hands_vector_126

        self.normalize_frame = normalize_hands_vector_126
        self.checkpoints: dict[str, dict] = {}
        self.models: list[dict] = []
        expected_labels = None
        expected_split = None
        for name in MODEL_NAMES:
            path = suite / name / "best.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {name} checkpoint: {path}")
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
                raise ValueError("The three checkpoints use different labels or data splits")
            feature_mode = checkpoint.get("feature_mode")
            if feature_mode not in {"xy", "xyz"}:
                raise ValueError(f"Unsupported feature mode in {path}: {feature_mode}")
            metrics_path = suite / name / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
            self.checkpoints[name] = checkpoint
            self.models.append({
                "id": name,
                "title": MODEL_TITLES[name],
                "feature_mode": feature_mode,
                "classes": len(labels),
                "best_epoch": checkpoint.get("epoch"),
                "test_accuracy": metrics.get("test", {}).get("accuracy"),
                "test_macro_f1": metrics.get("test", {}).get("macro_f1_supported"),
            })

    def predict(self, name: str, frames: list[list[float]]) -> dict:
        if name not in self.checkpoints:
            raise ValueError(f"Unknown model: {name}")
        if len(frames) != 60 or any(len(frame) != 126 for frame in frames):
            raise ValueError("Expected exactly 60 frames with 126 values each")
        raw = np.asarray(frames, dtype=np.float32)
        if raw.shape != (60, 126) or not np.isfinite(raw).all():
            raise ValueError("Frames must contain finite numeric values")
        if not np.any(raw):
            raise ValueError("No hand landmarks in the sequence")
        normalized = np.stack([self.normalize_frame(frame) for frame in raw])
        checkpoint = self.checkpoints[name]
        feature_mode = checkpoint["feature_mode"]
        if feature_mode == "xy":
            features = normalized.reshape(60, 42, 3)[..., :2].reshape(60, 84).copy()
        else:
            features = normalized
        with self.lock:
            model = self.loaded.get(name)
            if model is None:
                labels = checkpoint["labels"]
                base_width = int(checkpoint.get("model_config", {}).get("base_width", 16))
                model = build_model(name, features.shape[1], len(labels), base_width=base_width)
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                model = model.to(self.device).eval()
                self.loaded[name] = model
            with torch.inference_mode():
                tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
                probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        indices = np.argsort(probabilities)[::-1][:3]
        labels = checkpoint["labels"]
        top = [
            {
                "label": labels[int(index)]["label_original"],
                "class_uid": labels[int(index)]["class_uid"],
                "confidence": float(probabilities[index]),
            }
            for index in indices
        ]
        return {"model": name, "device": str(self.device), "top": top, **top[0]}


def create_app(*, run_dir: Path | None = None, voya_root: Path = DEFAULT_VOYA_ROOT,
               device: str = "auto") -> FastAPI:
    suite = choose_run_dir(run_dir)
    vendor_root = voya_root / "frontend" / "node_modules" / "@mediapipe" / "hands"
    if not (vendor_root / "hands.js").is_file():
        raise FileNotFoundError(f"MediaPipe browser package missing: {vendor_root}")
    predictor = Predictor(suite, voya_root, device)
    app = FastAPI(title="VOYA Lab Model Preview")
    app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
    app.mount("/vendor", StaticFiles(directory=vendor_root), name="vendor")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_ROOT / "index.html")

    @app.get("/api/models")
    async def list_models() -> dict:
        return {"run_dir": str(suite), "device": str(predictor.device), "models": predictor.models}

    @app.post("/api/predict")
    async def predict(request: PredictionRequest) -> dict:
        try:
            return predictor.predict(request.model, request.frames)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="A completed runs/compare_* directory")
    parser.add_argument("--voya-root", type=Path, default=DEFAULT_VOYA_ROOT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = create_app(run_dir=args.run_dir, voya_root=args.voya_root, device=args.device)
    print(f"Previewing {app.title} at http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
