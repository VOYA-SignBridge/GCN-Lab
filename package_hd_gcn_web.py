"""Build a portable local camera web ZIP for the two HD-GCN split variants."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VOYA = ROOT.parents[1] / "VOYA-Collector"
OUTPUT = ROOT / "exports" / "hdgcn_camera_web_mixed_and_signer_disjoint.zip"
RUNS = {
    "mixed": ROOT / "runs" / "compare_newresource_alphabet_voyaonly_sample_xyz_s42_full",
    "signer_disjoint": ROOT / "runs" / "compare_newresource_alphabet_voyaonly_signer_xyz_s42_full",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build() -> Path:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hdgcn-web-") as tmp:
        stage = Path(tmp) / "hdgcn_camera_web"
        stage.mkdir()
        for name in ("app.py", "requirements.txt", "start_windows.bat"):
            shutil.copy2(ROOT / "packaging" / "hdgcn_web" / name, stage / name)
        batch_path = stage / "start_windows.bat"
        batch_path.write_bytes(batch_path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
        shutil.copytree(ROOT / "web" / "static", stage / "static")
        js_path = stage / "static" / "app.js"
        js = js_path.read_text(encoding="utf-8")
        js = js.replace('"Split VOYA cũ"', '"Signer trộn"')
        js = js.replace("gói @mediapipe/hands của VOYA", "gói MediaPipe trong ZIP")
        js = js.replace("gói VOYA", "gói MediaPipe trong ZIP")
        js_path.write_text(js, encoding="utf-8")
        vendor = VOYA / "frontend" / "node_modules" / "@mediapipe" / "hands"
        if not (vendor / "hands.js").is_file():
            raise FileNotFoundError(f"Thiếu MediaPipe Hands: {vendor}")
        (stage / "vendor").mkdir()
        for source in vendor.iterdir():
            if source.is_file() and source.suffix in {".js", ".wasm", ".data", ".binarypb", ".tflite"}:
                shutil.copy2(source, stage / "vendor" / source.name)
        (stage / "models").mkdir()
        for name in ("__init__.py", "hd_gcn.py", "graph.py", "temporal.py"):
            shutil.copy2(ROOT / "labcore" / name, stage / "models" / name)
        shutil.copy2(VOYA / "processed" / "shared" / "normalization.py", stage / "normalization.py")
        (stage / "checkpoints").mkdir()
        info = {}
        for split, run in RUNS.items():
            checkpoint = run / "hd_gcn" / "best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            shutil.copy2(checkpoint, stage / "checkpoints" / f"hdgcn_{split}.pt")
            metrics = json.loads((run / "hd_gcn" / "metrics.json").read_text(encoding="utf-8"))
            info[split] = {
                "best_epoch": metrics["best_epoch"],
                "test_accuracy": metrics["test"]["accuracy"],
                "test_macro_f1_supported": metrics["test"]["macro_f1_supported"],
                "val_classes_with_support": metrics["classes_with_val_support"],
                "test_classes_with_support": metrics["classes_with_test_support"],
                "source_run": str(run),
            }
        (stage / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / "README.md").write_text(
            "# Web thử HD-GCN bằng camera\n\n"
            "Gói tự chứa web, hai checkpoint HD-GCN (`xyz`, 60 frame × 126 giá trị), mã mô hình, "
            "chuẩn hóa VOYA và MediaPipe Hands chạy trong trình duyệt. Không cần source VOYA.\n\n"
            "## Chạy trên Windows\n\n"
            "1. Cài Python 3.11 hoặc 3.12; máy cần Internet ở lần đầu để cài thư viện Python.\n"
            "2. Giải nén ZIP. Nhấp đúp `start_windows.bat` trong thư mục `hdgcn_camera_web`.\n"
            "3. Trình duyệt mở `http://127.0.0.1:8767`; cho phép truy cập camera. "
            "Chọn bản `trộn signer` hoặc `signer riêng`.\n\n"
            "Có thể chạy thủ công: `python -m pip install -r requirements.txt` rồi "
            "`python app.py --device auto`. Muốn ép CPU: `python app.py --device cpu`. "
            "MediaPipe được đóng gói sẵn; sau khi cài thư viện, web có thể chạy không cần Internet.\n\n"
            "## Kết quả trên tập test\n\n"
            "| Split | Accuracy | Macro-F1 |\n| --- | ---: | ---: |\n"
            f"| Trộn signer | {info['mixed']['test_accuracy']:.2%} | {info['mixed']['test_macro_f1_supported']:.2%} |\n"
            f"| Signer riêng | {info['signer_disjoint']['test_accuracy']:.2%} | {info['signer_disjoint']['test_macro_f1_supported']:.2%} |\n\n"
            "Chỉ nhận một tay cho bảng chữ cái. Web hiển thị nhãn lớn khi softmax >85%; "
            "top 3 vẫn hiện khi thấp hơn. Điểm softmax chưa phải xác suất đã hiệu chuẩn. "
            "Camera chỉ hoạt động trên localhost của người chạy; trang không gửi video lên dịch vụ bên ngoài.\n",
            encoding="utf-8",
        )
        manifest = {"files_sha256": {
            path.relative_to(stage).as_posix(): sha256(path)
            for path in sorted(stage.rglob("*")) if path.is_file()
        }}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, "hdgcn_camera_web/" + path.relative_to(stage).as_posix())
    return OUTPUT


if __name__ == "__main__":
    print(build())
