"""Smoke-test the standalone ZIP from an extracted temporary directory."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path


LAB = Path(__file__).resolve().parents[2]
ARCHIVE = LAB / "exports" / "hdgcn_camera_web_mixed_and_signer_disjoint.zip"


def verify() -> None:
    with tempfile.TemporaryDirectory(dir=LAB / "exports") as tmp:
        with zipfile.ZipFile(ARCHIVE) as archive:
            assert archive.testzip() is None
            archive.extractall(tmp)
        root = Path(tmp) / "hdgcn_camera_web"
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["files_sha256"].items():
            assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected
        assert b"\r\n" in (root / "start_windows.bat").read_bytes()
        sys.path.insert(0, str(root))
        from app import PredictionRequest, create_app
        app = create_app("cpu")
        routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        health = routes["/health"]()
        assert health["status"] == "ok" and len(health["models"]) == 2
        catalog = routes["/api/models"]()
        assert len(catalog["models"]) == 2 and len(catalog["runs"]) == 2
        for path in ("static/index.html", "static/app.js", "vendor/hands.js", "vendor/hands_solution_wasm_bin.wasm"):
            assert (root / path).is_file() and (root / path).stat().st_size > 0
        frame = [0.0] * 126
        for joint in range(21):
            frame[3 * joint:3 * joint + 3] = [0.4 + 0.01 * joint, 0.5 + 0.005 * joint, 0.001 * joint]
        for model_id in ("hdgcn_mixed", "hdgcn_signer_disjoint"):
            prediction = routes["/api/predict"](PredictionRequest(model=model_id, frames=[frame] * 60))
            assert prediction["model"] == model_id
            assert len(prediction["top"]) == 3
            assert 0 <= prediction["confidence"] <= 1
            print(model_id, "prediction route OK")
    print("Standalone ZIP verified")


if __name__ == "__main__":
    verify()
