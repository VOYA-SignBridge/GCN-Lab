"""Check the local preview API with one existing VOYA feature sequence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from run import DEFAULT_VOYA_ROOT, LAB_ROOT
from web_app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    app = create_app(run_dir=args.run_dir, device=args.device)
    client = TestClient(app)
    inventory = client.get("/api/models")
    assert inventory.status_code == 200, inventory.text
    assert len(inventory.json()["models"]) == 3
    for path in ("/", "/static/app.js", "/static/app.css", "/vendor/hands.js"):
        response = client.get(path)
        assert response.status_code == 200, (path, response.status_code)
    print("Static assets and model inventory: pass", flush=True)

    manifest = json.loads(
        (LAB_ROOT / "manifests" / "voya_alphabet_v1" / "manifest.json").read_text(encoding="utf-8")
    )
    feature = next(iter(manifest["feature_sha256"]))
    with np.load(DEFAULT_VOYA_ROOT / "dataset" / feature, allow_pickle=False) as archive:
        sequence = archive["sequence"].tolist()
    for name in ("voya_handgcn", "hd_gcn", "ctr_gcn"):
        response = client.post("/api/predict", json={"model": name, "frames": sequence})
        assert response.status_code == 200, (name, response.text)
        prediction = response.json()
        assert prediction["model"] == name and len(prediction["top"]) == 3
        assert 0 <= prediction["confidence"] <= 1
        print(f"{name}: {prediction['label']} ({prediction['confidence']:.3f})", flush=True)
    invalid = client.post("/api/predict", json={"model": "hd_gcn", "frames": [[0.0] * 126]})
    assert invalid.status_code == 422
    print("Web API: pass", flush=True)


if __name__ == "__main__":
    main()
