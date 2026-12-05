"""Build a single VOYA integration archive with mixed and signer-disjoint HD-GCN."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
VOYA = ROOT.parents[1] / "VOYA-Collector"
OUTPUT = ROOT / "exports" / "hdgcn_voya_mixed_and_signer_disjoint.zip"
RUNS = {
    "mixed": ROOT / "runs" / "compare_newresource_alphabet_voyaonly_sample_xyz_s42_full",
    "signer_disjoint": ROOT / "runs" / "compare_newresource_alphabet_voyaonly_signer_xyz_s42_full",
}
NAMES = {
    "mixed": ("bang-chu-cai-hdgcn-mixed", "Bảng chữ cái · HD-GCN · trộn signer"),
    "signer_disjoint": ("bang-chu-cai-hdgcn-signer-disjoint", "Bảng chữ cái · HD-GCN · signer riêng"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_labels() -> dict[str, dict]:
    path = ROOT.parent / "new_resource" / "labels.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["class_uid"]: row for row in rows}


def export_checkpoint(source: Path, target: Path, labels_by_uid: dict[str, dict], contract: dict) -> dict:
    raw = torch.load(source, map_location="cpu", weights_only=True)
    if raw.get("model") != "hd_gcn" or raw.get("feature_mode") != "xyz":
        raise ValueError(f"Expected a Lab HD-GCN xyz checkpoint: {source}")
    labels = raw["labels"]
    if [entry["index"] for entry in labels] != list(range(len(labels))):
        raise ValueError("Lab class indices are not sequential")
    idx_to_label = []
    for item in labels:
        row = labels_by_uid[item["class_uid"]]
        if (row["label_original"], row["language"], row["dialect"]) != (
            item["label_original"], "vn", "bang-chu-cai"
        ):
            raise ValueError(f"Class metadata mismatch: {item}")
        idx_to_label.append({
            "label_key": f"vn/alphabet/{row['slug']}",
            "label_slug": row["slug"],
            "label_original": row["label_original"],
            "language": "vn",
            "dialect": "bang-chu-cai",
        })
    if len({entry["label_key"] for entry in idx_to_label}) != len(idx_to_label):
        raise ValueError("Duplicate label_key")
    checkpoint = {
        "schema_version": "1.0",
        "model_state_dict": raw["state_dict"],
        "model_type": "LabHDGCN42",
        "model_config": raw["model_config"],
        "feature_dim": 126,
        "seq_len": 60,
        "num_classes": len(idx_to_label),
        "idx_to_label": idx_to_label,
        "normalization_version": raw["normalization_version"],
        "preprocess_contract": contract,
        "recognition_profile": "alphabet",
        "lab_source_checkpoint_sha256": sha256(source),
        "lab_split_mode": raw["split_mode"],
        "lab_split_seed": raw["split_seed"],
        "lab_best_epoch": raw["epoch"],
        "lab_prepared_split_sha256": raw["prepared_split_sha256"],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, target)
    return checkpoint


def build() -> Path:
    registry = json.loads((VOYA / "backend" / "realtime_service" / "config" / "models.json").read_text(encoding="utf-8"))
    original_entry = next(entry for entry in registry["models"] if entry["id"] == "bang-chu-cai")
    contract = original_entry["preprocess_contract"]
    labels_by_uid = canonical_labels()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="voya-hdgcn-") as tmp:
        stage = Path(tmp)
        integration = stage / "integration" / "app"
        integration.mkdir(parents=True)
        sources = {
            "hd_gcn.py": "lab_hd_gcn_42.py",
            "graph.py": "lab_hd_gcn_42_graph.py",
            "temporal.py": "lab_hd_gcn_42_temporal.py",
        }
        for source, target in sources.items():
            code = (ROOT / "labcore" / source).read_text(encoding="utf-8")
            if source == "hd_gcn.py":
                code = code.replace("from .graph import", "from .lab_hd_gcn_42_graph import")
                code = code.replace("from .temporal import", "from .lab_hd_gcn_42_temporal import")
            (integration / target).write_text(code, encoding="utf-8")
        shutil.copy2(ROOT / "packaging" / "hdgcn_voya" / "install.py", stage / "install.py")

        entries = []
        details = {}
        for key, run in RUNS.items():
            model_id, name = NAMES[key]
            relative = f"checkpoints/hdgcn_{key}.pt"
            source = run / "hd_gcn" / "best.pt"
            checkpoint = export_checkpoint(source, stage / relative, labels_by_uid, contract)
            metrics = json.loads((run / "hd_gcn" / "metrics.json").read_text(encoding="utf-8"))
            entries.append({
                "id": model_id,
                "name": name,
                "checkpoint_path": relative,
                "language": "vn",
                "dialect": "bang-chu-cai",
                "seq_len": 60,
                "feature_dim": 126,
                "normalization_version": "hands126_v1",
                "expected_contract_hash": None,
                "preprocess_contract": contract,
            })
            details[key] = {
                "source_run": str(run),
                "split_mode": checkpoint["lab_split_mode"],
                "best_epoch": checkpoint["lab_best_epoch"],
                "test_accuracy": metrics["test"]["accuracy"],
                "test_macro_f1_supported": metrics["test"]["macro_f1_supported"],
            }
        (stage / "config").mkdir()
        (stage / "config" / "registry_entries.json").write_text(
            json.dumps({"schema_version": "1.0", "models": entries}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (stage / "README.md").write_text(
            "# HD-GCN Lab → VOYA realtime\n\n"
            "Một ZIP chứa hai checkpoint HD-GCN 42 khớp bàn tay (`xyz`, 60 × 126), "
            "mục đăng ký `models.json`, mã kiến trúc và script tích hợp. Đây là bản chuyển thể của Lab, "
            "không phải mã/checkpoint HD-GCN toàn thân nguyên bản của bài báo.\n\n"
            "| Model ID | Split | Test accuracy | Test macro-F1 |\n| --- | --- | ---: | ---: |\n"
            f"| {entries[0]['id']} | Trộn signer | {details['mixed']['test_accuracy']:.2%} | {details['mixed']['test_macro_f1_supported']:.2%} |\n"
            f"| {entries[1]['id']} | Signer-disjoint | {details['signer_disjoint']['test_accuracy']:.2%} | {details['signer_disjoint']['test_macro_f1_supported']:.2%} |\n\n"
            "## Tích hợp vào VOYA checkout cục bộ\n\n"
            "Giải nén và chạy `python install.py D:\\VOYA\\VOYA-Collector`. Script chép hai checkpoint "
            "vào `backend/realtime_service/config/checkpoints`, ba file kiến trúc vào "
            "`backend/realtime_service/app`, thêm nhánh `LabHDGCN42` vào `model_loader.py` và "
            "gộp hai mục trong `config/registry_entries.json` vào `models.json`. "
            "Nó sao lưu `model_loader.py` và `models.json` trước khi sửa. Khởi động lại "
            "realtime_service, kiểm tra `/realtime/models`, rồi chọn model trong web VOYA.\n\n"
            "VOYA dùng model production từ backend/database trước nếu `BACKEND_URL` được đặt; "
            "khi đó `models.json` chỉ là fallback và cần đăng ký hai checkpoint qua luồng "
            "production của backend. Môi trường Docker cần mount checkpoint/code đến đúng các đường dẫn trên.\n\n"
            "Danh sách class đã nằm trong từng checkpoint dưới `idx_to_label`; "
            "`registry_entries.json` là cấu hình model, không phải bảng nhãn.\n",
            encoding="utf-8",
        )
        manifest = {
            "models": details,
            "files_sha256": {
                path.relative_to(stage).as_posix(): sha256(path)
                for path in sorted(stage.rglob("*")) if path.is_file()
            },
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage).as_posix())
    return OUTPUT


if __name__ == "__main__":
    print(build())
