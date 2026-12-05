"""Standalone local camera preview for two VOYA Lab HD-GCN checkpoints."""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from models.hd_gcn import HDGCN
from normalization import normalize_hands_vector_126


ROOT = Path(__file__).resolve().parent
MODEL_INFO = (
    ("mixed", "HD-GCN · trộn signer", "sample", "hdgcn_mixed"),
    ("signer_disjoint", "HD-GCN · signer riêng", "signer-disjoint", "hdgcn_signer_disjoint"),
)


class PredictionRequest(BaseModel):
    model: str
    frames: list[list[float]]


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch không tìm thấy CUDA; hãy dùng --device cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Predictor:
    def __init__(self, device_name: str):
        torch.set_num_threads(1)
        self.device = select_device(device_name)
        self.lock = threading.Lock()
        self.models: dict[str, tuple[HDGCN, list[dict]]] = {}
        self.catalog: list[dict] = []
        self.runs: list[dict] = []
        metadata = json.loads((ROOT / "model_info.json").read_text(encoding="utf-8"))
        for run_id, title, split_mode, model_id in MODEL_INFO:
            checkpoint = torch.load(ROOT / "checkpoints" / f"{model_id}.pt", map_location="cpu", weights_only=True)
            if (checkpoint.get("model") != "hd_gcn" or checkpoint.get("feature_mode") != "xyz"
                    or checkpoint.get("normalization_version") != "hands126_v1"):
                raise ValueError(f"Checkpoint không tương thích: {model_id}")
            labels = checkpoint["labels"]
            if len(labels) != 30 or [item["index"] for item in labels] != list(range(30)):
                raise ValueError(f"Sai thứ tự nhãn: {model_id}")
            config = checkpoint["model_config"]
            if config.get("input_dim") != 126 or config.get("output_dim") != len(labels):
                raise ValueError(f"Sai kích thước model: {model_id}")
            model = HDGCN(126, len(labels), base_width=int(config["base_width"]))
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
            try:
                model.to(self.device)
                with torch.inference_mode():
                    model(torch.zeros(1, 60, 126, device=self.device))
            except RuntimeError:
                if device_name != "auto" or self.device.type != "cuda":
                    raise
                self.device = torch.device("cpu")
                model.to(self.device)
                with torch.inference_mode():
                    model(torch.zeros(1, 60, 126))
            self.models[model_id] = model, labels
            self.runs.append({"id": run_id, "title": title, "split_mode": split_mode, "feature_mode": "xyz"})
            item = metadata[run_id]
            self.catalog.append({
                "id": model_id, "run_id": run_id, "architecture": "hd_gcn", "title": "HD-GCN",
                "feature_mode": "xyz", "split_mode": split_mode, "augmentation_profile": "full",
                "classes": len(labels), "best_epoch": item["best_epoch"],
                "test_accuracy": item["test_accuracy"], "test_macro_f1": item["test_macro_f1_supported"],
                "val_classes_with_support": item["val_classes_with_support"],
                "test_classes_with_support": item["test_classes_with_support"],
            })
        if self.device.type == "cpu":
            self.models = {name: (model.cpu(), labels) for name, (model, labels) in self.models.items()}

    def describe(self) -> dict:
        return {
            "default_run": "mixed", "device": str(self.device),
            "runs": self.runs, "models": self.catalog,
        }

    def predict(self, name: str, frames: list[list[float]]) -> dict:
        if name not in self.models:
            raise ValueError("Model không tồn tại")
        raw = np.asarray(frames, dtype=np.float32)
        if raw.shape != (60, 126) or not np.isfinite(raw).all():
            raise ValueError("Cần đúng 60 frame, mỗi frame 126 giá trị hữu hạn")
        if not np.any(raw):
            raise ValueError("Chưa tìm thấy khớp bàn tay")
        normalized = np.stack([normalize_hands_vector_126(frame, "hands126_v1") for frame in raw])
        model, labels = self.models[name]
        with self.lock, torch.inference_mode():
            inputs = torch.from_numpy(normalized).unsqueeze(0).to(self.device)
            probabilities = torch.softmax(model(inputs), dim=1)[0].cpu().numpy()
        top = []
        for index in np.argsort(probabilities)[::-1][:3]:
            label = labels[int(index)]
            top.append({
                "label": label["label_original"], "class_uid": label["class_uid"],
                "confidence": float(probabilities[index]),
            })
        return {"model": name, "device": str(self.device), "top": top, **top[0]}


def create_app(device: str = "auto") -> FastAPI:
    predictor = Predictor(device)
    app = FastAPI(title="HD-GCN Camera Test")
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    app.mount("/vendor", StaticFiles(directory=ROOT / "vendor"), name="vendor")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(ROOT / "static" / "index.html")

    @app.get("/api/models")
    def models() -> dict:
        return predictor.describe()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "device": str(predictor.device), "models": list(predictor.models)}

    @app.post("/api/predict")
    def predict(request: PredictionRequest) -> dict:
        try:
            return predictor.predict(request.model, request.frames)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    app = create_app(args.device)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Open {url}")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
