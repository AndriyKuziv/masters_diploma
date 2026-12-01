"""Train the CNN+RNN ASL word classifier and export all training diagnostics"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

import config as C
import data as data_lib
import evaluate as eval_lib
from model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tfrecord-dir", default=C.TFRECORD_DIR)
    p.add_argument("--out-dir", default=C.OUT_DIR)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--rnn-type", default="gru", choices=["gru", "lstm"])
    p.add_argument("--rnn-units", type=int, default=128)
    p.add_argument("--rnn-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--frames", type=int, default=C.FRAMES)
    p.add_argument("--crop-size", type=int, default=C.CROP_SIZE)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--class-balanced", action="store_true")
    p.add_argument("--no-mixed-precision", action="store_true")
    p.add_argument("--seed", type=int, default=1337)

    return p.parse_args()


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus and not args.no_mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
    print(f"Devices: {gpus or 'CPU only'} | policy: {keras.mixed_precision.global_policy().name}")

    meta = data_lib.load_meta(args.tfrecord_dir)
    classes = meta["classes"]
    num_classes = len(classes)
    stored_frames, stored_size = meta["stored_frames"], meta["stored_size"]
    if args.frames > stored_frames:
        raise SystemExit(f"--frames must be <= stored_frames ({stored_frames})")

    class_weights = (data_lib.balanced_class_weights(meta["counts"]["train"], classes)
                     if args.class_balanced else None)

    common = dict(frames=args.frames, crop_size=args.crop_size,
                  stored_frames=meta["stored_frames"], stored_crop=meta["stored_crop"])
    train_ds = data_lib.build_dataset(
        args.tfrecord_dir, "train", num_classes, args.batch_size, training=True,
        class_weights=class_weights, **common)
    val_ds = data_lib.build_dataset(
        args.tfrecord_dir, "val", num_classes, args.batch_size, **common)
    test_ds = data_lib.build_dataset(
        args.tfrecord_dir, "test", num_classes, args.batch_size, **common)

    n_train = meta["split_sizes"]["train"]
    steps_per_epoch = max(1, n_train // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr / 25,
        decay_steps=max(1, total_steps - warmup_steps),
        alpha=0.01, warmup_target=args.lr, warmup_steps=warmup_steps)

    model = build_model(
        num_classes, frames=args.frames, crop_size=args.crop_size,
        width=args.width, rnn_type=args.rnn_type,
        rnn_units=args.rnn_units, rnn_layers=args.rnn_layers,
        dropout=args.dropout)
    model.summary()

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=schedule,
                                         weight_decay=args.weight_decay, clipnorm=1.0),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                 keras.metrics.TopKCategoricalAccuracy(k=min(5, num_classes), name="top5")])

    run_dir = Path(args.out_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "model").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(run_dir / "checkpoints" / "best.keras"),
            monitor="val_accuracy", mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=args.patience,
            restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(str(run_dir / "training_log.csv")),
        keras.callbacks.TensorBoard(str(run_dir / "tensorboard" / stamp)),
        keras.callbacks.BackupAndRestore(str(run_dir / "backup")),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        callbacks=callbacks, verbose=1)

    model_path = run_dir / "model" / "asl_model.keras"
    model.save(model_path)
    (run_dir / "model" / "label_map.json").write_text(
        json.dumps({"classes": classes}, indent=2))
    (run_dir / "model" / "inference_config.json").write_text(json.dumps({
        "frames": args.frames, "crop_size": args.crop_size,
        "stored_frames": meta["stored_frames"], "stored_crop": meta["stored_crop"]
    }, indent=2))
    (run_dir / "history.json").write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()},
                   indent=2))

    try:
        model.export(str(run_dir / "model" / "saved_model"))    # Keras 3
    except AttributeError:
        model.save(str(run_dir / "model" / "saved_model"), save_format="tf")
    print(f"Saved model -> {model_path}")

    eval_lib.plot_history(history.history, run_dir / "plots")
    eval_lib.evaluate_model(model, test_ds, classes, run_dir)


if __name__ == "__main__":
    main()
