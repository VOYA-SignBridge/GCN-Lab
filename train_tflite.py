"""Train independent TensorFlow models and export browser-ready float32 TFLite.

Run ``python train_tflite.py --list`` for the seven supported experiments.
TensorFlow is imported only when training, so plans can be inspected first.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from run import DEFAULT_VOYA_ROOT, LAB_ROOT, EarlyStopper, _load, _loader, _metrics


VISIGN = LAB_ROOT.parent / "dataset" / "ViSignLanguage-Video" / "processed_xyz_16x9"
ALPHABET_MIXED = LAB_ROOT / "manifests" / "new_resource_alphabet_sample_s42_v1"
ALPHABET_DISJOINT = LAB_ROOT / "manifests" / "new_resource_alphabet_signer_v1"
PRESETS = {
    **{f"alphabet_mixed_{model}": ("alphabet", "sample", ALPHABET_MIXED, model)
       for model in ("voya_handgcn", "hd_gcn", "ctr_gcn")},
    **{f"alphabet_disjoint_{model}": ("alphabet", "signer-disjoint", ALPHABET_DISJOINT, model)
       for model in ("voya_handgcn", "hd_gcn", "ctr_gcn")},
    "visign_voya_handgcn": ("visign", "sample", VISIGN, "voya_handgcn"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _batch(dataset, indices):
    samples = [dataset[int(index)] for index in indices]
    x = np.stack([sample[0].numpy() for sample in samples]).astype(np.float32)
    y = np.asarray([int(sample[1]) for sample in samples], dtype=np.int32)
    return x, y


def _plateau_learning_rate(current_lr: float, bad_epochs: int, patience: int,
                           factor: float, min_lr: float) -> float:
    """Reduce after each full plateau window; caller resets bad_epochs on F1 improvement."""
    if bad_epochs == 0 or bad_epochs % patience:
        return current_lr
    return min(current_lr, max(min_lr, current_lr * factor))


def _evaluate(model, dataset, labels, batch_size, tf):
    truth, predicted = [], []
    total_loss = 0.0
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="sum")
    for start in range(0, len(dataset), batch_size):
        x, y = _batch(dataset, range(start, min(start + batch_size, len(dataset))))
        logits = model(tf.convert_to_tensor(x), training=False)
        if not np.isfinite(logits.numpy()).all():
            raise RuntimeError("TensorFlow produced non-finite evaluation logits")
        total_loss += float(loss_fn(y, logits).numpy())
        truth.extend(y.tolist())
        predicted.extend(np.argmax(logits.numpy(), axis=1).tolist())
    report = _metrics(truth, predicted, labels)
    report["loss"] = total_loss / len(dataset)
    return report


def _export_tflite(model, output: Path, input_dim: int, tf):
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    @tf.function(input_signature=[tf.TensorSpec([1, 60, input_dim], tf.float32, name="skeleton")])
    def serve(skeleton):
        return model(skeleton, training=False)

    # In TF 2.21 on Windows, converting a tracked subclassed Model can emit
    # VAR_HANDLE/READ_VARIABLE ops with uninitialized weights. Freeze the
    # trained variables into constants before conversion instead.
    frozen = convert_variables_to_constants_v2(serve.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    output.write_bytes(converter.convert())
    interpreter = tf.lite.Interpreter(model_path=str(output))
    interpreter.allocate_tensors()
    sample = np.zeros((1, 60, input_dim), dtype=np.float32)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], sample)
    interpreter.invoke()
    if not np.isfinite(interpreter.get_tensor(interpreter.get_output_details()[0]["index"])).all():
        raise RuntimeError("TFLite export produced non-finite logits on a zero input")
    return interpreter


def _verify_export(model, interpreter, dataset, input_dim, tf):
    sample, _ = _batch(dataset, [0])
    if sample.shape != (1, 60, input_dim):
        raise ValueError(f"Unexpected browser input shape: {sample.shape}")
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    if input_detail["dtype"] != np.float32 or tuple(input_detail["shape"]) != sample.shape:
        raise ValueError("TFLite input contract is not float32 [1,60,input_dim]")
    interpreter.set_tensor(input_detail["index"], sample)
    interpreter.invoke()
    lite = interpreter.get_tensor(output_detail["index"])
    # Browser TFLite runs on CPU. GPU kernels can produce slightly different
    # float32 logits even when the exported CPU model matches TensorFlow CPU.
    with tf.device("/CPU:0"):
        reference = model(tf.convert_to_tensor(sample), training=False).numpy()
    if not np.isfinite(lite).all() or not np.isfinite(reference).all():
        raise RuntimeError("TFLite or TensorFlow produced non-finite validation logits")
    error = float(np.max(np.abs(lite - reference)))
    if not np.isfinite(error) or error > 1e-2:
        raise RuntimeError(f"TFLite and TensorFlow logits disagree: max_abs_error={error:.6g}")
    return error


def train_one(preset: str, options, out_dir: Path):
    import tensorflow as tf
    from labcore.tf_models import build_tf_model

    scope, split_mode, manifest_dir, model_name = PRESETS[preset]
    if not (manifest_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Prepared split missing: {manifest_dir / 'manifest.json'}")
    random.seed(options.seed)
    np.random.seed(options.seed)
    tf.keras.utils.set_random_seed(options.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if options.require_gpu and not gpus:
        raise RuntimeError("--require-gpu was set, but TensorFlow sees no GPU; use WSL2 with a CUDA build")
    print(f"{preset}: TensorFlow devices: {gpus or 'CPU only'}", flush=True)
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    arguments = SimpleNamespace(
        scope=scope, split_mode=split_mode, split_seed=42, manifest_dir=manifest_dir,
        voya_root=Path(options.voya_root), msl_manifest=None, feature_mode="xyz",
        augmentation_profile=options.augmentation_profile,
    )
    datasets, manifest, source_dir = _load(arguments)
    from processed.train_utils.augmentation import augment_config_dict
    input_dim = 126
    model = build_tf_model(model_name, input_dim, len(manifest["labels"]), options.base_width)
    probe = model(tf.zeros([1, 60, input_dim], tf.float32), training=False)
    if tuple(probe.shape) != (1, len(manifest["labels"])) or not np.isfinite(probe.numpy()).all():
        raise RuntimeError(f"Invalid model output shape or values for {preset}")
    optimizer = tf.keras.optimizers.AdamW(learning_rate=options.learning_rate, weight_decay=1e-4)
    criterion = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function(input_signature=[tf.TensorSpec([None, 60, input_dim], tf.float32),
                                  tf.TensorSpec([None], tf.int32)])
    def step(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = criterion(y, logits)
            if model.losses:
                loss += tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    out_dir.mkdir(parents=True, exist_ok=False)
    stopper = EarlyStopper(options.early_stopping_patience, options.early_stopping_min_delta)
    history = []
    weights_path = out_dir / "best.weights.h5"
    rng = np.random.default_rng(options.seed)
    early_stopped = False
    for epoch in range(1, options.epochs + 1):
        epoch_lr = float(optimizer.learning_rate.numpy())
        order = rng.permutation(len(datasets["train"]))
        loss_total = 0.0
        for start in range(0, len(order), options.batch_size):
            x, y = _batch(datasets["train"], order[start:start + options.batch_size])
            batch_loss = float(step(x, y).numpy())
            if not math.isfinite(batch_loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss_total += batch_loss * len(y)
        validation = _evaluate(model, datasets["val"], manifest["labels"], options.batch_size, tf)
        improved, reset, stop = stopper.step(validation["macro_f1_supported"], epoch)
        next_lr = (_plateau_learning_rate(epoch_lr, stopper.bad_epochs,
                   options.lr_plateau_patience, options.lr_factor, options.min_learning_rate)
                   if options.lr_scheduler == "plateau" else epoch_lr)
        lr_reduced = next_lr < epoch_lr
        if lr_reduced:
            optimizer.learning_rate.assign(next_lr)
        record = {"epoch": epoch, "train_loss": loss_total / len(order),
                  "val_loss": validation["loss"], "val_accuracy": validation["accuracy"],
                  "val_macro_f1_supported": validation["macro_f1_supported"],
                  "improved": improved, "reset_patience": reset,
                  "epochs_without_improvement": stopper.bad_epochs,
                  "learning_rate": epoch_lr, "next_learning_rate": next_lr,
                  "lr_reduced": lr_reduced}
        history.append(record)
        print(json.dumps({"preset": preset, **record}, ensure_ascii=False, allow_nan=False), flush=True)
        if improved:
            model.save_weights(weights_path)
        if stop:
            early_stopped = True
            break
    model.load_weights(weights_path)
    validation = _evaluate(model, datasets["val"], manifest["labels"], options.batch_size, tf)
    test = _evaluate(model, datasets["test"], manifest["labels"], options.batch_size, tf)
    tflite_path = out_dir / "model.tflite"
    interpreter = _export_tflite(model, tflite_path, input_dim, tf)
    parity_error = _verify_export(model, interpreter, datasets["val"], input_dim, tf)
    (out_dir / "labels.json").write_text(
        json.dumps(manifest["labels"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "preset": preset, "architecture": model_name, "framework": "tensorflow",
        "scope": scope, "split_mode": split_mode, "split_seed": 42,
        "source_manifest": str(source_dir / "manifest.json"),
        "source_manifest_sha256": _sha256(source_dir / "manifest.json"),
        "source_split_sha256": manifest.get("source_split_sha256"),
        "prepared_split_sha256": manifest.get("split_sha256"),
        "normalization_version": manifest.get("normalization_version", "hands126_v1"),
        "feature_mode": "xyz", "input_shape": [1, 60, 126], "input_dtype": "float32",
        "joint_order": "MediaPipe hand 0..20, hand 21..41; xyz per joint",
        "output": "logits; apply softmax for display confidence",
        "labels_file": "labels.json", "tflite_file": "model.tflite",
        "tflite_sha256": _sha256(tflite_path), "tflite_max_abs_logit_error": parity_error,
        "augmentation_profile": options.augmentation_profile, "seed": options.seed,
        "learning_rate_initial": options.learning_rate,
        "lr_scheduler": {"type": options.lr_scheduler,
                         "monitor": "val_macro_f1_supported" if options.lr_scheduler == "plateau" else None,
                         "patience": options.lr_plateau_patience,
                         "factor": options.lr_factor, "min_learning_rate": options.min_learning_rate},
        "base_width": options.base_width if model_name != "voya_handgcn" else None,
        "training_device": "GPU" if gpus else "CPU",
        "augmentation": augment_config_dict(options.augmentation_profile),
        "tensorflow_version": tf.__version__,
        "trainable_parameters": int(np.sum([np.prod(v.shape) for v in model.trainable_variables])),
        "tf_model_source_sha256": _sha256(LAB_ROOT / "labcore" / "tf_models.py"),
        "trainer_source_sha256": _sha256(Path(__file__)),
        "exporter_source_sha256": _sha256(Path(__file__)),
        "best_epoch": stopper.best_epoch, "epochs_trained": len(history),
        "early_stopped": early_stopped, "selection_metric": "val_macro_f1_supported",
        "validation_accuracy": validation["accuracy"],
        "validation_macro_f1_supported": validation["macro_f1_supported"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1_supported": test["macro_f1_supported"],
        "classes_with_val_support": validation["classes_with_support"],
        "classes_with_test_support": test["classes_with_support"],
    }
    (out_dir / "model_info.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"metadata": metadata, "history": history, "validation": validation, "test": test},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(out_dir), "model_tflite": str(tflite_path),
                      "test_accuracy": test["accuracy"],
                      "test_macro_f1_supported": test["macro_f1_supported"]},
                     ensure_ascii=False), flush=True)


def export_existing_run(run_dir: Path, voya_root: Path):
    """Repair or re-export a finished TensorFlow run without retraining."""
    import tensorflow as tf
    from labcore.tf_models import build_tf_model

    run_dir = run_dir.resolve()
    info_path = run_dir / "model_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("preset") not in PRESETS or info.get("input_shape") != [1, 60, 126]:
        raise ValueError(f"Not a supported TFLite training run: {run_dir}")
    labels = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
    model = build_tf_model(info["architecture"], 126, len(labels), info.get("base_width") or 16)
    model(tf.zeros([1, 60, 126], tf.float32), training=False)
    model.load_weights(run_dir / "best.weights.h5")
    source_dir = Path(info["source_manifest"]).parent
    args = SimpleNamespace(scope=info["scope"], split_mode=info["split_mode"],
                           split_seed=info["split_seed"], manifest_dir=source_dir,
                           voya_root=voya_root, msl_manifest=None,
                           feature_mode="xyz", augmentation_profile="none")
    datasets, manifest, _ = _load(args)
    if manifest["labels"] != labels or _sha256(source_dir / "manifest.json") != info["source_manifest_sha256"]:
        raise ValueError("Source manifest or labels changed since training")
    with tempfile.TemporaryDirectory(dir=run_dir) as temporary:
        temporary_model = Path(temporary) / "model.tflite"
        interpreter = _export_tflite(model, temporary_model, 126, tf)
        error = _verify_export(model, interpreter, datasets["val"], 126, tf)
        temporary_model.replace(run_dir / "model.tflite")
    info["tflite_sha256"] = _sha256(run_dir / "model.tflite")
    info["tflite_max_abs_logit_error"] = error
    info["exporter_source_sha256"] = _sha256(Path(__file__))
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["metadata"] = info
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "tflite_sha256": info["tflite_sha256"],
                      "max_abs_logit_error": error}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--preset", choices=tuple(PRESETS))
    selection.add_argument("--all", action="store_true", help="Train all seven presets sequentially")
    selection.add_argument("--list", action="store_true", help="Show the seven presets")
    selection.add_argument("--check", action="store_true", help="Check all seven prepared manifests without TensorFlow")
    selection.add_argument("--smoke", action="store_true", help="Build and convert all seven untrained models to test TFLite ops")
    selection.add_argument("--export-run", type=Path, help="Re-export a finished run from best.weights.h5, without training")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-scheduler", choices=("plateau", "none"), default="plateau",
                        help="Reduce LR when validation macro-F1 stops improving")
    parser.add_argument("--lr-plateau-patience", type=int, default=3)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0)
    parser.add_argument("--augmentation-profile", choices=("none", "spatial", "temporal", "full"), default="full")
    parser.add_argument("--base-width", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--voya-root", type=Path, default=DEFAULT_VOYA_ROOT)
    parser.add_argument("--require-gpu", action="store_true", help="Fail before training if TensorFlow does not see a GPU")
    parser.add_argument("--out-dir", type=Path, help="New output directory; never overwrites an existing run")
    options = parser.parse_args()
    if options.epochs < 1 or options.batch_size < 1 or options.early_stopping_patience < 0:
        parser.error("epochs/batch-size must be positive; patience must be nonnegative")
    if not (math.isfinite(options.learning_rate) and options.learning_rate > 0):
        parser.error("learning-rate must be finite and positive")
    if options.lr_plateau_patience < 1 or not (0 < options.lr_factor < 1):
        parser.error("lr-plateau-patience must be positive and lr-factor must be between 0 and 1")
    if not (math.isfinite(options.min_learning_rate) and
            0 < options.min_learning_rate <= options.learning_rate):
        parser.error("min-learning-rate must be positive and no greater than learning-rate")
    if (options.lr_scheduler == "plateau" and options.early_stopping_patience > 0 and
            options.lr_plateau_patience >= options.early_stopping_patience):
        parser.error("lr-plateau-patience must be less than early-stopping-patience")
    if options.base_width < 16 or options.base_width % 4:
        parser.error("base-width must be >=16 and divisible by four")
    if options.list:
        for name, (scope, split, manifest, model) in PRESETS.items():
            print(f"{name}: {scope} | {split} | {model} | {manifest}")
        return
    if options.check:
        for name, (scope, split, directory, model) in PRESETS.items():
            path = directory / "manifest.json"
            if not path.is_file():
                raise FileNotFoundError(f"{name}: missing {path}")
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("split_mode") != split or manifest.get("split_seed") != 42:
                raise ValueError(f"{name}: manifest split/seed does not match preset")
            if sorted(int(label["index"]) for label in manifest["labels"]) != list(range(len(manifest["labels"]))):
                raise ValueError(f"{name}: label indices are not contiguous")
            print(f"{name}: manifest metadata OK, {len(manifest['labels'])} classes, {path}")
        return
    if options.smoke:
        import tensorflow as tf
        from labcore.tf_models import build_tf_model

        for name, (_, _, directory, model_name) in PRESETS.items():
            labels = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["labels"]
            model = build_tf_model(model_name, 126, len(labels), options.base_width)
            logits = model(tf.zeros([1, 60, 126], tf.float32), training=False)
            if tuple(logits.shape) != (1, len(labels)):
                raise RuntimeError(f"{name}: wrong output shape: {logits.shape}")
            with tempfile.TemporaryDirectory() as temporary:
                _export_tflite(model, Path(temporary) / "model.tflite", 126, tf)
            print(f"{name}: TFLite built-in conversion passed", flush=True)
            tf.keras.backend.clear_session()
            gc.collect()
        return
    if options.export_run:
        export_existing_run(options.export_run, options.voya_root)
        return
    selected = list(PRESETS) if options.all else [options.preset]
    name = "suite" if options.all else options.preset
    root = options.out_dir or LAB_ROOT / "runs" / f"tflite_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{name}"
    if root.exists():
        raise FileExistsError(f"Output directory already exists: {root}")
    for preset in selected:
        train_one(preset, options, root / preset if options.all else root)
        import tensorflow as tf
        tf.keras.backend.clear_session()
        gc.collect()


if __name__ == "__main__":
    main()
