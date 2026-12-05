"""Install the two packaged Lab HD-GCN models into a local VOYA checkout.

Run from an extracted archive: python install.py D:\\VOYA\\VOYA-Collector
The script changes only the realtime service, its local model registry and the
two new checkpoint paths. Existing model entries are preserved.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


MODEL_TYPE = "LabHDGCN42"
LOADER_MARKER = "# Lab HD-GCN 42-hand-joint checkpoint support."
LOADER_ANCHOR = "    model_type = str(ckpt.get(\"model_type\") or \"\").strip()"
LOADER_BRANCH = '''    # Lab HD-GCN 42-hand-joint checkpoint support.
    if str(ckpt.get("model_type") or "").strip() == "LabHDGCN42":
        from .lab_hd_gcn_42 import HDGCN
        config = ckpt.get("model_config") or {}
        return HDGCN(
            input_dim=int(ckpt["feature_dim"]),
            output_dim=int(ckpt["num_classes"]),
            base_width=int(config["base_width"]),
        )
'''


def install(archive_root: Path, voya_root: Path) -> None:
    archive_root = archive_root.resolve()
    voya_root = voya_root.resolve()
    app_dir = voya_root / "backend" / "realtime_service" / "app"
    config_dir = voya_root / "backend" / "realtime_service" / "config"
    loader_path = app_dir / "model_loader.py"
    registry_path = config_dir / "models.json"
    if not loader_path.is_file() or not registry_path.is_file():
        raise FileNotFoundError("Expected a VOYA checkout with realtime_service/app and config")

    entries = json.loads((archive_root / "config" / "registry_entries.json").read_text(encoding="utf-8"))["models"]
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(registry.get("models"), list):
        raise ValueError("VOYA models.json has no models list")
    ids = {entry["id"] for entry in entries}
    if len(ids) != 2:
        raise ValueError("Expected two distinct HD-GCN model IDs")
    for entry in entries:
        source = archive_root / entry["checkpoint_path"]
        if not source.is_file():
            raise FileNotFoundError(source)

    loader = loader_path.read_text(encoding="utf-8")
    if LOADER_MARKER not in loader:
        if loader.count(LOADER_ANCHOR) != 1:
            raise ValueError("VOYA model_loader.py changed; integrate the LabHDGCN42 branch manually")
        loader = loader.replace(LOADER_ANCHOR, LOADER_BRANCH + LOADER_ANCHOR, 1)

    for name in ("lab_hd_gcn_42.py", "lab_hd_gcn_42_graph.py", "lab_hd_gcn_42_temporal.py"):
        shutil.copy2(archive_root / "integration" / "app" / name, app_dir / name)
    for entry in entries:
        target = config_dir / entry["checkpoint_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive_root / entry["checkpoint_path"], target)

    if loader_path.read_text(encoding="utf-8") != loader:
        shutil.copy2(loader_path, loader_path.with_suffix(".py.hdgcn-backup"))
        loader_path.write_text(loader, encoding="utf-8")
    merged = [entry for entry in registry["models"] if entry.get("id") not in ids] + entries
    if merged != registry["models"]:
        shutil.copy2(registry_path, registry_path.with_suffix(".json.hdgcn-backup"))
        registry["models"] = merged
        registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Installed:", ", ".join(sorted(ids)))
    print("Restart VOYA realtime_service, then check /realtime/models.")
    print("If BACKEND_URL supplies production models, the backend database takes priority over models.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voya_root", type=Path, help="VOYA-Collector checkout")
    args = parser.parse_args()
    install(Path(__file__).resolve().parent, args.voya_root)
