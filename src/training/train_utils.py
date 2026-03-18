import numpy as np
import torch
from tqdm import tqdm

from src.training.metrics import compute_binary_metrics


def detect_positive_class(class_to_idx: dict, class_names: list[str]):
    positive_candidates = ["generated", "genereted", "fake", "synthetic", "diffusion"]

    positive_class_name = None
    for c in positive_candidates:
        if c in class_to_idx:
            positive_class_name = c
            break

    if positive_class_name is None:
        positive_class_idx = 1
        positive_class_name = class_names[positive_class_idx]
    else:
        positive_class_idx = class_to_idx[positive_class_name]

    return positive_class_name, positive_class_idx


def run_one_epoch(model, loader, criterion, optimizer, device, epoch, mode="train",
                  positive_class_idx=1, scaler=None, use_amp=False):
    is_train = (mode == "train")
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_targets = []
    all_preds = []
    all_probs = []

    progress_bar = tqdm(loader, desc=f"{mode.capitalize()} Epoch {epoch}", leave=False)

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        probs = torch.softmax(logits, dim=1)
        pos_probs = probs[:, positive_class_idx]
        preds = torch.argmax(probs, dim=1)

        binary_labels = (labels == positive_class_idx).long()
        binary_preds = (preds == positive_class_idx).long()

        running_loss += loss.item() * images.size(0)
        all_targets.extend(binary_labels.detach().cpu().numpy())
        all_preds.extend(binary_preds.detach().cpu().numpy())
        all_probs.extend(pos_probs.detach().cpu().numpy())

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    metrics = compute_binary_metrics(all_targets, all_preds, all_probs)
    metrics["loss"] = float(epoch_loss)

    return metrics, all_targets, all_preds, all_probs


def is_improved(val_metrics: dict, best_auc: float) -> bool:
    return (not np.isnan(val_metrics["roc_auc"])) and (val_metrics["roc_auc"] > best_auc)