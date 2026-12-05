"""Verify the ZIP by installing it into a disposable copy of VOYA realtime."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import torch


LAB = Path(__file__).resolve().parents[2]
VOYA = LAB.parents[1] / "VOYA-Collector"
ARCHIVE = LAB / "exports" / "hdgcn_voya_mixed_and_signer_disjoint.zip"


def verify() -> None:
    # This checkout's realtime service pins Pydantic 1; the Lab host may have 2.
    import pydantic
    if int(pydantic.__version__.split(".")[0]) >= 2:
        import pydantic.v1 as pydantic_v1
        sys.modules["pydantic"] = pydantic_v1

    old_checkpoint = torch.load(
        VOYA / "backend" / "realtime_service" / "config" / "checkpoints"
        / "handgcn_alphabet_20260913_153844.pt",
        map_location="cpu", weights_only=True,
    )
    old_labels = old_checkpoint["idx_to_label"]
    old_keys = {item["label_original"]: item["label_key"] for item in old_labels.values()}

    with tempfile.TemporaryDirectory(dir=LAB / "exports") as temp:
        temp_root = Path(temp)
        with zipfile.ZipFile(ARCHIVE) as archive:
            archive.extractall(temp_root / "package")
        package = temp_root / "package"
        manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["files_sha256"].items():
            actual = hashlib.sha256((package / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise AssertionError(f"ZIP hash mismatch: {relative}")

        replica = temp_root / "VOYA-Collector"
        app_dir = replica / "backend" / "realtime_service" / "app"
        config_dir = replica / "backend" / "realtime_service" / "config"
        shutil.copytree(VOYA / "backend" / "realtime_service" / "app", app_dir)
        config_dir.mkdir(parents=True)
        shutil.copy2(VOYA / "backend" / "realtime_service" / "config" / "models.json", config_dir / "models.json")
        sys.path.insert(0, str(package))
        from install import install

        install(package, replica)
        sys.path.insert(0, str(replica / "backend" / "realtime_service"))
        from app.contracts import validate_checkpoint_schema, validate_checkpoint_vs_registry
        from app.model_loader import build_model_from_checkpoint
        from app.schemas import RegistryModelEntry
        sys.path.insert(0, str(LAB))
        from labcore.hd_gcn import HDGCN as LabHDGCN

        entries = {
            item["id"]: item
            for item in json.loads((config_dir / "models.json").read_text(encoding="utf-8"))["models"]
        }
        torch.set_num_threads(1)
        for split, suffix in (("mixed", "mixed"), ("signer_disjoint", "signer-disjoint")):
            model_id = "bang-chu-cai-hdgcn-" + suffix
            entry = RegistryModelEntry.parse_obj(entries[model_id])
            checkpoint = torch.load(config_dir / entry.checkpoint_path, map_location="cpu", weights_only=True)
            validate_checkpoint_schema(checkpoint)
            validate_checkpoint_vs_registry(checkpoint, entry)
            assert checkpoint["num_classes"] == 30
            assert all(old_keys[label["label_original"]] == label["label_key"] for label in checkpoint["idx_to_label"])
            model = build_model_from_checkpoint(checkpoint)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            original = torch.load(
                LAB / "runs" / ("compare_newresource_alphabet_voyaonly_sample_xyz_s42_full"
                if split == "mixed" else "compare_newresource_alphabet_voyaonly_signer_xyz_s42_full")
                / "hd_gcn" / "best.pt", map_location="cpu", weights_only=True,
            )
            baseline = LabHDGCN(126, 30, base_width=16)
            baseline.load_state_dict(original["state_dict"], strict=True)
            baseline.eval()
            sample = torch.randn(1, 60, 126)
            with torch.inference_mode():
                output = model(sample)
                expected = baseline(sample)
            assert output.shape == (1, 30) and torch.isfinite(output).all()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            print(split, "validated", checkpoint["lab_best_epoch"], "classes", checkpoint["num_classes"])

        install(package, replica)
        final_models = json.loads((config_dir / "models.json").read_text(encoding="utf-8"))["models"]
        assert sum(item["id"].startswith("bang-chu-cai-hdgcn-") for item in final_models) == 2
    print("ZIP and VOYA integration verified")


if __name__ == "__main__":
    verify()
