"""Prepare, verify, and train VOYA-only skeleton experiments in this Lab.

Run `python run.py --help`. No dataset files are copied into the Lab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from labcore.data import load_voya, prepare_voya
from labcore.models import MODEL_NAMES, build_model


LAB_ROOT = Path(__file__).resolve().parent
DEFAULT_VOYA_ROOT = LAB_ROOT.parent.parent / "VOYA-Collector"
MODELS = MODEL_NAMES


def manifest_path(scope: str, split_mode: str = "frozen", split_seed: int = 42) -> Path:
    if split_mode == "frozen":
        return LAB_ROOT / "manifests" / f"voya_{scope}_v1"
    return LAB_ROOT / "manifests" / f"voya_{scope}_signer_disjoint_s{split_seed}_v1"


def _lab_source_sha256() -> str:
    """Identify the exact Lab implementation when this folder has no Git commit."""
    digest = hashlib.sha256()
    for path in sorted((LAB_ROOT / "labcore").glob("*.py")) + [LAB_ROOT / "run.py"]:
        digest.update(path.relative_to(LAB_ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


class EarlyStopper:
    """Track validation macro-F1; patience 0 disables early stopping."""

    def __init__(self, patience: int, min_delta: float):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = float("-inf")
        self.reference_score = float("-inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    def step(self, score: float, epoch: int) -> tuple[bool, bool, bool]:
        # Always keep the highest-scoring checkpoint. min_delta only controls
        # whether the patience counter resets.
        new_best = score > self.best_score
        if new_best:
            self.best_score = score
            self.best_epoch = epoch
        significant = score > self.reference_score + self.min_delta
        if significant:
            self.reference_score = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return new_best, significant, self.patience > 0 and self.bad_epochs >= self.patience


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but PyTorch reports it unavailable")
        return torch.device("cpu")
    try:
        # An exact match in get_arch_list() is too strict: e.g. sm_86 cubins
        # are binary-compatible with a newer sm_89 GPU. Test an actual kernel.
        probe = torch.ones((2, 2), device="cuda")
        _ = (probe @ probe).sum().item()
        torch.cuda.synchronize()
    except RuntimeError as exc:
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but a test kernel failed") from exc
        print(f"CUDA test kernel failed ({exc}); using CPU.")
        return torch.device("cpu")
    return torch.device("cuda")


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _loader(dataset, *, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def _metrics(truth: list[int], predicted: list[int], labels: list[dict]) -> dict:
    total = len(truth)
    if total == 0:
        raise ValueError("Cannot evaluate an empty split")
    size = len(labels)
    confusion = [[0] * size for _ in range(size)]
    for actual, guess in zip(truth, predicted, strict=True):
        confusion[actual][guess] += 1
    per_class = []
    f1_supported = []
    for label in labels:
        idx = label["index"]
        tp = confusion[idx][idx]
        support = sum(confusion[idx])
        predicted_count = sum(row[idx] for row in confusion)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        if support:
            f1_supported.append(f1)
        per_class.append({
            "index": idx,
            "class_uid": label["class_uid"],
            "label_original": label["label_original"],
            "support": support,
            "correct": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return {
        "samples": total,
        "accuracy": sum(confusion[i][i] for i in range(size)) / total,
        "macro_f1_supported": sum(f1_supported) / len(f1_supported) if f1_supported else 0.0,
        "classes_with_support": len(f1_supported),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def _evaluate(model: nn.Module, loader: DataLoader, labels: list[dict], device: torch.device) -> dict:
    model.eval()
    truth: list[int] = []
    predicted: list[int] = []
    loss_sum = 0.0
    with torch.inference_mode():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            truth.extend(y.cpu().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
    result = _metrics(truth, predicted, labels)
    result["loss"] = loss_sum / result["samples"]
    return result


def _load(args):
    directory = Path(args.manifest_dir) if args.manifest_dir else manifest_path(args.scope, args.split_mode, args.split_seed)
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"Run prepare first: {directory / 'manifest.json'}")
    repo = Path(args.voya_root).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    datasets, manifest = load_voya(repo, directory, args.feature_mode)
    if any(len(datasets[split]) == 0 for split in ("train", "val", "test")):
        raise ValueError("The prepared train/val/test splits must all contain samples")
    if manifest.get("split_mode") == "signer-disjoint":
        total = len(manifest["labels"])
        val_covered = total - len(manifest["classes_without_val"])
        test_covered = total - len(manifest["classes_without_test"])
        print(
            f"Signer-disjoint coverage: val {val_covered}/{total} classes, "
            f"test {test_covered}/{total} classes. "
            "Early stopping uses only classes present in val; interpret metrics with this coverage.",
            file=sys.stderr, flush=True,
        )
    return datasets, manifest, directory


def command_prepare(args) -> None:
    destination = Path(args.output) if args.output else manifest_path(args.scope, args.split_mode, args.split_seed)
    manifest = prepare_voya(
        Path(args.voya_root), destination, args.scope,
        split_mode=args.split_mode, split_seed=args.split_seed,
    )
    print(json.dumps({
        "manifest": str(destination / "manifest.json"),
        "scope": args.scope,
        "split_mode": manifest["split_mode"],
        "classes": len(manifest["labels"]),
        "selected_rows": manifest["selected_rows"],
        "usable_rows": manifest["usable_rows"],
        "rejected_by_label": manifest["rejected_by_label"],
        "classes_without_train": [item["label_original"] for item in manifest["classes_without_train"]],
        "classes_without_val": manifest["classes_without_val"],
        "classes_without_test": manifest["classes_without_test"],
        "signers_per_split": manifest.get("signers_per_split"),
        "duplicate_source_rows_removed": manifest.get("duplicate_source_rows_removed", 0),
    }, ensure_ascii=False, indent=2))


def command_smoke(args) -> None:
    datasets, manifest, _ = _load(args)
    _seed(args.seed)
    device = _device(args.device)
    batch = next(iter(_loader(datasets["train"], batch_size=2, shuffle=False, seed=args.seed)))
    x, y, _ = batch
    x, y = x.to(device), y.to(device)
    input_dim = x.shape[-1]
    results = {}
    for name in MODELS:
        model = build_model(name, input_dim, len(manifest["labels"]), base_width=args.base_width).to(device)
        model.train()
        logits = model(x)
        if tuple(logits.shape) != (len(y), len(manifest["labels"])):
            raise AssertionError(f"Bad {name} logits: {tuple(logits.shape)}")
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        results[name] = {
            "input_shape": list(x.shape),
            "logits_shape": list(logits.shape),
            "loss": float(loss.detach().cpu()),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    print(json.dumps({"device": str(device), "base_width": args.base_width, "models": results}, indent=2))


def command_train(args) -> dict:
    from labcore.reporting import export_test_report

    datasets, manifest, directory = _load(args)
    _seed(args.seed)
    device = _device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Training {args.model} on {device} ({device_name})", flush=True)
    input_dim = 84 if args.feature_mode == "xy" else 126
    model = build_model(args.model, input_dim, len(manifest["labels"]), base_width=args.base_width).to(device)
    train_loader = _loader(datasets["train"], batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_loader = _loader(datasets["val"], batch_size=args.batch_size, shuffle=False, seed=args.seed)
    test_loader = _loader(datasets["test"], batch_size=args.batch_size, shuffle=False, seed=args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    split_tag = "" if manifest.get("split_mode", "frozen") == "frozen" else f"_{manifest['split_mode']}_ss{manifest['split_seed']}"
    run_dir = Path(args.out_dir) if args.out_dir else LAB_ROOT / "runs" / (
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{args.model}_{args.scope}{split_tag}_{args.feature_mode}_s{args.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    stopper = EarlyStopper(args.early_stopping_patience, args.early_stopping_min_delta)
    history = []
    checkpoint = run_dir / "best.pt"
    early_stopped = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        seen = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            seen += len(y)
        validation = _evaluate(model, val_loader, manifest["labels"], device)
        record = {
            "epoch": epoch,
            "train_loss": train_loss / seen,
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1_supported": validation["macro_f1_supported"],
        }
        improved, significant, should_stop = stopper.step(validation["macro_f1_supported"], epoch)
        record["improved"] = improved
        record["reset_patience"] = significant
        record["epochs_without_improvement"] = stopper.bad_epochs
        history.append(record)
        print(json.dumps(record))
        if improved:
            torch.save({
                "model": args.model,
                "model_config": model.get_config(),
                "state_dict": model.state_dict(),
                "feature_mode": args.feature_mode,
                "split_mode": manifest.get("split_mode", "frozen"),
                "split_seed": manifest.get("split_seed"),
                "labels": manifest["labels"],
                "source_manifest": str(directory / "manifest.json"),
                "source_split_sha256": manifest["source_split_sha256"],
                "prepared_split_sha256": manifest["split_sha256"],
                "repo_commit": manifest["repo_commit"],
                "lab_source_sha256": _lab_source_sha256(),
                "seed": args.seed,
                "epoch": epoch,
                "selection_metric": "val_macro_f1_supported",
                "selection_score": stopper.best_score,
            }, checkpoint)
        if should_stop:
            early_stopped = True
            print(f"Early stopping at epoch {epoch}; best epoch {stopper.best_epoch}.")
            break
    best = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(best["state_dict"])
    validation = _evaluate(model, val_loader, manifest["labels"], device)
    test = _evaluate(model, test_loader, manifest["labels"], device)
    report = {
        "model": args.model,
        "feature_mode": args.feature_mode,
        "scope": args.scope,
        "split_mode": manifest.get("split_mode", "frozen"),
        "split_seed": manifest.get("split_seed"),
        "classes_with_val_support": validation["classes_with_support"],
        "classes_with_test_support": test["classes_with_support"],
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "epochs_trained": len(history),
        "early_stopped": early_stopped,
        "early_stopping": {
            "metric": "val_macro_f1_supported",
            "patience": args.early_stopping_patience,
            "min_delta": args.early_stopping_min_delta,
            "enabled": args.early_stopping_patience > 0,
        },
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "base_width": args.base_width if args.model != "voya_handgcn" else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "model_config": model.get_config(),
        "best_epoch": best["epoch"],
        "history": history,
        "validation": validation,
        "test": test,
        "repo_commit": manifest["repo_commit"],
        "lab_source_sha256": _lab_source_sha256(),
        "source_split_sha256": manifest["source_split_sha256"],
        "prepared_split_sha256": manifest["split_sha256"],
    }
    report["artifacts"] = export_test_report(run_dir, report)
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "best_epoch": best["epoch"],
                      "epochs_trained": len(history), "early_stopped": early_stopped,
                      "test_accuracy": test["accuracy"], "test_macro_f1_supported": test["macro_f1_supported"]}, indent=2))
    return {"run_dir": str(run_dir), "report": report}


def command_compare(args) -> None:
    """Run all architectures on the same prepared split and training settings."""
    from labcore.reporting import write_comparison_report

    split_tag = "" if args.split_mode == "frozen" else f"_{args.split_mode}_ss{args.split_seed}"
    suite = Path(args.out_dir) if args.out_dir else LAB_ROOT / "runs" / (
        f"compare_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{args.scope}{split_tag}_{args.feature_mode}_s{args.seed}"
    )
    suite.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in MODELS:
        args.model = name
        args.out_dir = suite / name
        result = command_train(args)
        report = result["report"]
        rows.append({
            "model": name,
            "device": report["device"],
            "parameters": report["parameters"],
            "best_epoch": report["best_epoch"],
            "epochs_trained": report["epochs_trained"],
            "early_stopped": report["early_stopped"],
            "validation_accuracy": report["validation"]["accuracy"],
            "validation_macro_f1_supported": report["validation"]["macro_f1_supported"],
            "test_accuracy": report["test"]["accuracy"],
            "test_macro_f1_supported": report["test"]["macro_f1_supported"],
            "test_confusion_matrix_png": f"{name}/{report['artifacts']['confusion_matrix_png']}",
            "test_confusion_counts_csv": f"{name}/{report['artifacts']['confusion_counts_csv']}",
            "run_dir": result["run_dir"],
        })
    summary = {
        "scope": args.scope, "feature_mode": args.feature_mode,
        "split_mode": report["split_mode"], "split_seed": report["split_seed"],
        "classes_with_val_support": report["classes_with_val_support"],
        "classes_with_test_support": report["classes_with_test_support"],
        "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "base_width": args.base_width, "runs": rows,
        "device": rows[0]["device"],
        "lab_source_sha256": _lab_source_sha256(),
    }
    (suite / "comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_report = write_comparison_report(suite, summary)
    print(json.dumps({"comparison": str(suite / "comparison.json"),
                      "report": str(markdown_report), "runs": rows}, indent=2))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voya-root", type=Path, default=DEFAULT_VOYA_ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Audit VOYA features and write Lab-only split manifests")
    prepare.add_argument("--scope", choices=("all", "alphabet"), default="all")
    prepare.add_argument("--split-mode", choices=("frozen", "signer-disjoint"), default="frozen")
    prepare.add_argument("--split-seed", type=int, default=42)
    prepare.add_argument("--output", type=Path)
    prepare.set_defaults(function=command_prepare)
    for command in ("smoke", "train", "compare"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--scope", choices=("all", "alphabet"), default="all")
        sub.add_argument("--split-mode", choices=("frozen", "signer-disjoint"), default="frozen")
        sub.add_argument("--split-seed", type=int, default=42)
        sub.add_argument("--manifest-dir", type=Path)
        sub.add_argument("--feature-mode", choices=("xy", "xyz"), default="xy")
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        sub.add_argument("--base-width", type=int, default=16,
                         help="HD/CTR channel width; 64 matches the paper schedule, 16 is CPU friendly")
        if command in ("train", "compare"):
            if command == "train":
                sub.add_argument("--model", choices=MODELS, required=True)
            sub.add_argument("--epochs", type=int, default=20)
            sub.add_argument("--batch-size", type=int, default=16)
            sub.add_argument("--learning-rate", type=float, default=1e-3)
            sub.add_argument("--early-stopping-patience", type=int, default=10,
                             help="Stop after this many epochs without validation macro-F1 improvement; 0 disables")
            sub.add_argument("--early-stopping-min-delta", type=float, default=0.0,
                             help="Minimum validation macro-F1 increase counted as improvement")
            sub.add_argument("--out-dir", type=Path, help="Fresh directory for checkpoint and metrics")
            sub.set_defaults(function=command_train if command == "train" else command_compare)
        else:
            sub.set_defaults(function=command_smoke)
    args = parser.parse_args()
    if getattr(args, "epochs", 1) < 1 or getattr(args, "batch_size", 1) < 1:
        parser.error("epochs and batch-size must be positive")
    if args.command != "prepare" and (args.base_width < 16 or args.base_width % 4):
        parser.error("base-width must be at least 16 and divisible by four")
    if args.command in ("train", "compare") and (
        args.early_stopping_patience < 0
        or not math.isfinite(args.early_stopping_min_delta)
        or args.early_stopping_min_delta < 0
    ):
        parser.error("early-stopping-patience and early-stopping-min-delta must be nonnegative")
    args.function(args)


if __name__ == "__main__":
    main()
