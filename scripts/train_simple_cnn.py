import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.datasets.image_dataset import (
    SafeImageFolder, safe_pil_loader, is_valid_image, get_simple_cnn_transforms
)
from src.models.simple_cnn import SimpleCNN
from src.training.train_utils import run_one_epoch, detect_positive_class, is_improved
from src.utils.common import set_seed, get_device, print_device_info
from src.utils.io_utils import load_json, save_json, save_history_to_csv, save_predictions_csv


def abs_from_root(rel_path: str) -> str:
    return os.path.join(PROJECT_ROOT, rel_path)


def ensure_parent_dir(filepath: str) -> None:
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)


def main():
    config_path = abs_from_root(os.path.join("configs", "simple_cnn.json"))
    config = load_json(config_path)

    config["train_dir"] = abs_from_root(config["train_dir"])
    config["val_dir"] = abs_from_root(config["val_dir"])
    config["best_model_path"] = abs_from_root(config["best_model_path"])
    config["history_csv_path"] = abs_from_root(config["history_csv_path"])
    config["best_predictions_csv"] = abs_from_root(config["best_predictions_csv"])
    config["best_summary_json"] = abs_from_root(config["best_summary_json"])

    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("TRAIN_DIR =", config["train_dir"])
    print("VAL_DIR =", config["val_dir"])

    if not os.path.isdir(config["train_dir"]):
        raise FileNotFoundError(f"Не найдена папка train: {config['train_dir']}")
    if not os.path.isdir(config["val_dir"]):
        raise FileNotFoundError(f"Не найдена папка val/test: {config['val_dir']}")

    ensure_parent_dir(config["best_model_path"])
    ensure_parent_dir(config["history_csv_path"])
    ensure_parent_dir(config["best_predictions_csv"])
    ensure_parent_dir(config["best_summary_json"])

    device = get_device()
    set_seed(config["seed"])
    print_device_info(device)

    train_transform, val_transform = get_simple_cnn_transforms(config["img_size"])

    train_dataset = SafeImageFolder(
        root=config["train_dir"],
        transform=train_transform,
        is_valid_file=is_valid_image,
        loader=safe_pil_loader
    )

    val_dataset = SafeImageFolder(
        root=config["val_dir"],
        transform=val_transform,
        is_valid_file=is_valid_image,
        loader=safe_pil_loader
    )

    print("Train classes:", train_dataset.classes)
    print("Train class_to_idx:", train_dataset.class_to_idx)
    print("Train size:", len(train_dataset))

    print("Val classes:", val_dataset.classes)
    print("Val class_to_idx:", val_dataset.class_to_idx)
    print("Val size:", len(val_dataset))

    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            f"Классы train и val не совпадают:\n"
            f"train: {train_dataset.classes}\n"
            f"val:   {val_dataset.classes}"
        )

    if len(train_dataset.classes) != 2:
        raise ValueError(
            f"Ожидалось 2 класса, но найдено {len(train_dataset.classes)}"
        )

    class_names = train_dataset.classes
    class_to_idx = train_dataset.class_to_idx
    positive_class_name, positive_class_idx = detect_positive_class(class_to_idx, class_names)

    print(f"Положительный класс: '{positive_class_name}' (idx={positive_class_idx})")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=(device == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=(device == "cuda")
    )

    model = SimpleCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    best_auc = -1.0
    best_epoch = -1
    best_val_metrics = None
    best_val_targets = None
    best_val_preds = None
    best_val_probs = None
    history_rows = []

    for epoch in range(1, config["epochs"] + 1):
        print(f"\n===== Epoch {epoch}/{config['epochs']} =====")

        train_metrics, _, _, _ = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            mode="train",
            positive_class_idx=positive_class_idx,
            scaler=None,
            use_amp=False
        )

        with torch.no_grad():
            val_metrics, val_targets, val_preds, val_probs = run_one_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                mode="val",
                positive_class_idx=positive_class_idx,
                scaler=None,
                use_amp=False
            )

        row = {
            "epoch": epoch,

            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "train_specificity": train_metrics["specificity"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_mcc": train_metrics["mcc"],
            "train_tp": train_metrics["tp"],
            "train_tn": train_metrics["tn"],
            "train_fp": train_metrics["fp"],
            "train_fn": train_metrics["fn"],

            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_specificity": val_metrics["specificity"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_mcc": val_metrics["mcc"],
            "val_tp": val_metrics["tp"],
            "val_tn": val_metrics["tn"],
            "val_fp": val_metrics["fp"],
            "val_fn": val_metrics["fn"],
        }

        history_rows.append(row)
        save_history_to_csv(history_rows, config["history_csv_path"])

        print(
            f"TRAIN | loss={train_metrics['loss']:.4f} | "
            f"acc={train_metrics['accuracy']:.4f} | "
            f"roc_auc={train_metrics['roc_auc']:.4f} | "
            f"pr_auc={train_metrics['pr_auc']:.4f} | "
            f"precision={train_metrics['precision']:.4f} | "
            f"recall={train_metrics['recall']:.4f} | "
            f"f1={train_metrics['f1']:.4f}"
        )

        print(
            f"VAL   | loss={val_metrics['loss']:.4f} | "
            f"acc={val_metrics['accuracy']:.4f} | "
            f"roc_auc={val_metrics['roc_auc']:.4f} | "
            f"pr_auc={val_metrics['pr_auc']:.4f} | "
            f"precision={val_metrics['precision']:.4f} | "
            f"recall={val_metrics['recall']:.4f} | "
            f"f1={val_metrics['f1']:.4f} | "
            f"specificity={val_metrics['specificity']:.4f} | "
            f"mcc={val_metrics['mcc']:.4f}"
        )

        if is_improved(val_metrics, best_auc):
            best_auc = val_metrics["roc_auc"]
            best_epoch = epoch
            best_val_metrics = val_metrics.copy()
            best_val_targets = val_targets
            best_val_preds = val_preds
            best_val_probs = val_probs

            torch.save(model.state_dict(), config["best_model_path"])
            save_predictions_csv(
                best_val_targets,
                best_val_preds,
                best_val_probs,
                config["best_predictions_csv"]
            )

            summary = {
                "best_epoch": best_epoch,
                "selection_metric": "val_roc_auc",
                "positive_class_name": positive_class_name,
                "positive_class_idx": positive_class_idx,
                "class_names": class_names,
                "train_size": len(train_dataset),
                "val_size": len(val_dataset),
                "architecture": "SimpleCNN",
                "best_model_path": config["best_model_path"],
                "predictions_csv": config["best_predictions_csv"],
                "history_csv": config["history_csv_path"],
                "val_metrics": best_val_metrics
            }

            save_json(summary, config["best_summary_json"])
            print(f"Лучшая модель сохранена: {config['best_model_path']}")

    print("\nОбучение завершено.")
    print(f"Лучший epoch: {best_epoch}")
    print(f"Лучший val ROC AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()