"""Diagnostics: learning curves, confusion matrix, per-class F1, top-k accuracy."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

import config as C
import data as data_lib
import model as model_lib   # noqa: F401 registers the custom layers for loading


def plot_history(history, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)
    panels = [("accuracy", "Top-1 accuracy"), ("loss", "Loss"), ("top5", "Top-5 accuracy")]
    panels = [p for p in panels if p[0] in history]

    fig, axes = plt.subplot(1, len(panels), figsize=(6 * len(panels), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (key, title) in zip(axes, panels):
        ax.plot(epochs, history[key], label="train")
        if f"val_{key}" in history:
            ax.plot(epochs, history[f"val_{key}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Training history")
    fig.tight_layout()
    fig.savefig(out_dir / "training_history.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, classes, out_dir):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    size = max(6.0, min(0.45 * len(classes), 30.0))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Normalized confusion matrix")
    if len(classes) <= 40:
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
        if len(classes) <= 20:
            for i in range(len(classes)):
                for j in range(len(classes)):
                    if norm[i, j] > 0.005:
                        ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                                fontsize=6, color="w" if norm[i, j] < 0.6 else "k")
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(Path(out_dir) / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return cm


def plot_per_class_f1(report, classes, out_dir):
    f1 = np.array([report[c]["f1-score"] for c in classes])
    order = np.argsort(f1)
    shown = order[:40] if len(classes) > 40 else order
    fig, ax = plt.subplots(figsize=(9, max(4, 0.25 * len(shown))))
    ax.barh(range(len(shown)), f1[shown], color="steelblue")
    ax.set_yticks(range(len(shown)), [classes[i] for i in shown], fontsize=7)
    ax.set_xlabel("F1-score")
    ax.set_title("Per-class F1 (worst classes first)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "per_class_f1.png", dpi=150)
    plt.close(fig)


def plot_topk(y_true, y_prob, out_dir, max_k=5):
    ks = list(range(1, min(max_k, y_prob.shape[1]) + 1))
    ranking = np.argsort(-y_prob, axis=1)
    accs = [float(np.mean([y_true[i] in ranking[i, :k] for i in range(len(y_true))]))
            for k in ks]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar([str(k) for k in ks], accs, color="darkorange")
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("k")
    ax.set_ylabel("accuracy")
    ax.set_title("Top-k accuracy (test)")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "topk_accuracy.png", dpi=150)
    plt.close()

    return dict(zip((f"top{k}" for k in ks), accs))


def evaluate_model(model, dataset, classes, out_dir):
    out_dir = Path(out_dir)
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    y_prob = model.predict(dataset, verbose=1)
    y_true = np.concatenate([y.numpy() for _, y in dataset], axis=0).argmax(axis=1)
    y_pred = y_prob.argmax(axis=1)

    cm = plot_confusion_matrix(y_true, y_pred, classes, plots)
    topk = plot_topk(y_true, y_prob, plots)
    report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                   target_names=classes, output_dict=True,
                                   zero_division=0)
    plot_per_class_f1(report, classes, plots)

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-off_diag, axis=None), cm.shape))[0][:15]
    confusions = [{"true": classes[i], "predicted": classes[j], "count": int(off_diag[i, j])}
                  for i, j in pairs if off_diag[i, j] > 0]

    metrics = {
        "test_accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        **topk,
        "most_confused_pairs": confusions,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, labels=range(len(classes)),
                              target_names=classes, zero_division=0))
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print(json.dumps({k: v for k, v in metrics.items() if k != "most_confused_pairs"},
                     indent=2))

    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(Path(C.OUT_DIR) / "model" / "asl_model.keras"))
    p.add_argument("--tfrecord-dir", default=C.TFRECORD_DIR)
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default=C.OUT_DIR)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    meta = data_lib.load_meta(args.tfrecord_dir)
    classes = meta["classes"]
    model = keras.models.load_model(args.model)
    cfg = json.loads((Path(args.model).parent / "inference_config.json").read_text())

    ds = data_lib.build_dataset(
        args.tfrecord_dir, args.split, len(classes), args.batch_size,
        frames=cfg["frames"], crop_size=cfg["crop_size"],
        stored_frames=meta["stored_frames"], stored_crop=meta["stored_crop"])

    history_path = Path(args.out_dir) / "history.json"
    if history_path.exists():
        plot_history(json.loads(history_path.read_text()), Path(args.out_dir) / "plots")
    evaluate_model(model, ds, classes, Path(args.out_dir))


if __name__ == "__main__":
    main()
