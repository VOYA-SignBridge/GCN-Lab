"""Export readable classification reports from the saved test metrics."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _display_labels(per_class: list[dict]) -> list[str]:
    names = [str(item["label_original"]) for item in per_class]
    duplicates = Counter(names)
    return [f"{name} [{item['index']}]" if duplicates[name] > 1 else name
            for name, item in zip(names, per_class, strict=True)]


def _write_matrix(path: Path, matrix: np.ndarray, labels: list[str], *, normalized: bool) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual \\ predicted", *labels])
        for label, row in zip(labels, matrix, strict=True):
            values = [f"{value:.4f}" for value in row] if normalized else row.tolist()
            writer.writerow([label, *values])


def export_test_report(run_dir: Path, report: dict) -> dict[str, str]:
    """Write count/recall matrices, a heatmap, and per-class test metrics."""
    test = report["test"]
    per_class = test["per_class"]
    labels = _display_labels(per_class)
    counts = np.asarray(test["confusion_matrix"], dtype=np.int64)
    size = len(labels)
    if counts.shape != (size, size) or counts.sum() != test["samples"]:
        raise ValueError("Test confusion matrix does not match the reported labels or sample count")
    support = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, support, out=np.zeros_like(counts, dtype=float), where=support != 0)

    counts_file = "test_confusion_counts.csv"
    normalized_file = "test_confusion_row_normalized.csv"
    image_file = "test_confusion_matrix.png"
    classes_file = "test_per_class.csv"
    _write_matrix(run_dir / counts_file, counts, labels, normalized=False)
    _write_matrix(run_dir / normalized_file, normalized, labels, normalized=True)
    with (run_dir / classes_file).open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ("index", "class_uid", "label_original", "support", "correct", "precision", "recall", "f1")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: item[field] for field in fields} for item in per_class)

    # A full 1000-class PNG would require a multi-gigapixel figure. Keep the
    # complete CSVs above and render the most supported classes for inspection.
    shown = sorted(range(size), key=lambda index: (-int(support[index, 0]), index))[:60]
    shown_labels = [labels[index] for index in shown]
    shown_counts = counts[np.ix_(shown, shown)]
    shown_normalized = normalized[np.ix_(shown, shown)]
    shown_size = len(shown)
    side = max(9, shown_size * 0.48)
    fig, ax = plt.subplots(figsize=(side + 1.5, side))
    image = ax.imshow(shown_normalized * 100, vmin=0, vmax=100, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(shown_size), labels=shown_labels, rotation=90, fontsize=7 if shown_size > 25 else 8)
    ax.set_yticks(range(shown_size), labels=shown_labels, fontsize=7 if shown_size > 25 else 8)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    subset = f" | top {shown_size} classes by support" if shown_size < size else ""
    ax.set_title(f"{report['model']} | Test confusion matrix | n={test['samples']}{subset}")
    for row, col in np.argwhere(shown_counts > 0):
        ax.text(col, row, str(shown_counts[row, col]), ha="center", va="center",
                fontsize=6 if shown_size > 25 else 7,
                color="white" if shown_normalized[row, col] >= 0.55 else "black")
    fig.colorbar(image, ax=ax, label="Share of true class (%)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(run_dir / image_file, dpi=160)
    plt.close(fig)
    return {
        "confusion_counts_csv": counts_file,
        "confusion_row_normalized_csv": normalized_file,
        "confusion_matrix_png": image_file,
        "per_class_csv": classes_file,
    }


def write_comparison_report(suite: Path, summary: dict) -> Path:
    """Create a single Markdown report that shows all three test heatmaps."""
    lines = [
        "# So sánh ba kiến trúc trên " + {
            "multivsl": "Multi-VSL", "visign": "ViSignLanguage-Video",
        }.get(summary.get("scope"), "VOYA"),
        "",
        f"- Phạm vi: `{summary['scope']}`; đầu vào: `{summary['feature_mode']}`; seed: `{summary['seed']}`.",
        ("- Chia theo mẫu, phân tầng từng nhãn: signer có thể xuất hiện ở train/val/test; "
         "test đo người ký đã thấy, không phải khả năng tổng quát sang signer mới."
         if summary.get("split_mode") == "sample" else
         f"- Chế độ chia: `{summary.get('split_mode', 'frozen')}`."),
        f"- Thiết bị: `{summary.get('device', 'not recorded')}`.",
        f"- Augmentation train: `{summary.get('augmentation', {}).get('profile', 'none')}`; val/test không augmentation.",
        (f"- Train bổ sung: {summary['external_train']['samples']} clip từ MSL-ABC "
         f"(B/C/I/L/O/U/V); val/test chỉ gồm VOYA. "
         f"[Nguồn, CC BY 4.0]({summary['external_train']['citation']})."
         if summary.get("external_train") else "- Train bổ sung: không."),
        f"- Epoch tối đa: {summary['epochs']}; early stopping patience: {summary['early_stopping_patience']}.",
        "- Chọn checkpoint theo macro-F1 validation; accuracy và macro-F1 test dùng để báo cáo.",
        "- Macro-F1 được tính trên các lớp có mẫu trong split tương ứng.",
        "- Ma trận: hàng là nhãn thật, cột là nhãn dự đoán; màu là tỷ lệ theo hàng, số trong ô là số mẫu.",
    ]
    audit_path = suite / "split_audit.json"
    if summary.get("split_mode") == "sample" and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        lines.append(
            f"- [Kiểm tra split](split_audit.json): train/test chung "
            f"{audit['pairwise_overlap']['train_test']['shared_signer']} signer và "
            f"{audit['pairwise_overlap']['train_test']['shared_signer_session']} phiên thu; "
            f"{audit['test_rows_same_session_as_train']}/{audit['test_rows_with_session_id']} "
            "mẫu test có session_id thuộc phiên đã thấy ở train."
        )
    lines.extend([
        "",
        "| Mô hình | Tham số | Epoch chạy | Epoch tốt nhất | Val macro-F1 | Test accuracy | Test macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in summary["runs"]:
        lines.append(
            f"| `{row['model']}` | {row['parameters']:,} | {row['epochs_trained']} | "
            f"{row['best_epoch']} | {row['validation_macro_f1_supported']:.4f} | "
            f"{row['test_accuracy']:.4f} | {row['test_macro_f1_supported']:.4f} |"
        )
    for row in summary["runs"]:
        name = row["model"]
        lines.extend([
            "", f"## {name}", "",
            f"![Test confusion matrix for {name}]({name}/test_confusion_matrix.png)", "",
            f"[Số mẫu]({name}/test_confusion_counts.csv) · "
            f"[Tỷ lệ theo nhãn thật]({name}/test_confusion_row_normalized.csv) · "
            f"[Metric từng lớp]({name}/test_per_class.csv) · "
            f"[Metric đầy đủ]({name}/metrics.json)",
        ])
    path = suite / "comparison_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
